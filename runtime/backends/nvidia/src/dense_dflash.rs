// =============================================================================
// File: dense_dflash.rs
// Description: NVIDIA's dense engine's layered DFlash drafter, a child of a layered program's pass (Gemma 4 31B's
//              z-lab/gemma-4-31B-it-DFlash today): the device side of the shared plan (`tenta_pool_runtime::draft_contexts`):
//              the drafter's image and buffers on the card, the capture of the taps inside the target's pass, the append of a
//              pass's rows to the drafter's paged context pool, and the draft pass of its layers over the target's raw word
//              rows and its tied head, in the encoding the release holds its word table in (`Q6_K`, affine or `BF16`).
// Example: engine.attach_layered_drafter(&shape, DFlashEncoding::Q8_0, &image)?; let proposals = engine.layered_draft(seat, position, anchor, 15)?;
// =============================================================================

//! **A child of the target's program, not a second engine** (ADR-0016 amendment of 2026-12-07, AMD's design): the
//! dense engine's one drafter, out of Gemma 4's module so every layered program shares it. Gemma's pass
//! copies the residual after each layer the drafter names into its capture ([`LayeredDrafter::capture`], queued inside the
//! pass, so a recorded decode graph carries it), and behind the pass, on the same stream, the drafter appends the pass's rows
//! to their seats' contexts (`fc` over the six taps, `hidden_norm`, then each layer's context key and value products, the key
//! norm and the rotary, the halves written at the seats' positions of the paged pool). A decode, verify or chained step's
//! append is queued on the engine's stream at the step's queueing, so a chained step's rows are appended in stream order
//! behind it and no chained lane needs a capture of its own (AMD's lanes are its queue's; NVIDIA's chain is one stream).
//!
//! **A prompt pass's append waits for the drafter's next use** ([`DEFERRED_PROMPT_PASSES`]): the pass captures its taps in
//! half precision into a prompt slot of its own, the append is planned and its uploads queued behind the pass, and its
//! launches are queued, in the order the appends were planned, before the next draft, the next pass that is not a prompt's,
//! or a prompt pass that finds every slot taken. So a prompt's first token is picked before its appends run: each prompt
//! chunk settles the card before the next is queued, and the appends cost 1.5 to 3.8 % of the first token on Gemma 4 31B
//! where they ran behind each chunk. The launches are the ones an append behind its pass would queue over the same bytes
//! (the card test `a_deferred_prompt_append_writes_the_contexts_bits_of_one_in_line`), and the target never reads them.
//!
//! **A narrow pass none of whose seats asked a draft waits too** (2026-12-10): a decode or chained step of at most
//! [`NARROW_CAPTURE_ROWS`] rows behind which the host's gate drafted nothing (`DraftContexts::asked`) captures its `f32`
//! taps as every narrow pass does, and the capture is copied behind the pass into a prompt slot, packed after the narrow
//! passes already waiting there ([`CaptureTo::Packed`]), its append planned and uploaded and its launches left to wait in
//! the same order as a prompt pass's. They run over the pass's own rows on the same kernels, so each position's
//! keys and values are the bits of the append behind its pass, and every append still runs in the order it was planned
//! (a block given back and taken by another seat is written by the later append last). A seat released, started again or
//! let go takes its rows out (an append whose seats are all gone is never queued): at 32 clients on the 31B's pair the gate
//! holds most rounds plain and its seats are let go after `DRAFTER_IDLE_PASSES`, so their last passes' appends never run.
//! As vLLM 0.34 keeps its drafter current where no draft runs (`DFlashSpeculator::propose` stores the context's keys and
//! values with `num_speculative_tokens == 0`), the drafter's contexts are whole wherever a draft reads them: here the
//! waiting appends are queued before any draft, before any pass that is not narrow or whose seats asked, and before a pass
//! finds no slot room.
//!
//! **A draft** gathers the raw word rows of `[anchor, mask × 15]` through Gemma's own gather of its word table, in
//! whatever encoding the release holds it (`Gemma4Part::word_rows`: the GGUF's `Q6_K`, an MLX release's affine table, a
//! `BF16` one; no embedding scale: the publisher feeds the table's rows), runs the five layers (the attention over every seat of the pass in one launch,
//! `dflash_paged_attention_f16`: the four sliding layers causal under a radius of 2,047, the full layer non-causal over the
//! seat's whole context and its block), the drafter's final norm through Gemma's head norm, Gemma's tied head in the same encoding
//! (`Gemma4Part::head_rows`) and the greedy pick. The target's bits never read a draft; a draft's rows differ between
//! encodings as the tables do. The drafter's soft-cap changes no greedy proposal, so none is applied.
//!
//! **The sliding layers keep only their window** (the shared `DraftContexts::ring_windows`, 2026-12-09, as vLLM's sliding
//! cache groups): the four sliding layers' keys and values are reserved at the rings' size and backed by the rings' own
//! extents; a seat that holds a context writes and reads them through its ring's row of the table, which names its ring's
//! blocks round and round, and the full layer keeps every position through the seat's own row. The attention walks a
//! sliding row's keys from `q - 2047` on, position by position, so it never reads a ring block a later position took.
//!
//! Nothing here is exact against another engine: the target's verify decides every token, so a wrong or stale draft only
//! costs speed. Every kernel still has one fixed order, so a draft is a function of its inputs.

use std::collections::HashMap;
use std::sync::Arc;

use tenta_device::plugin::repr::{DraftProposalRepr, SamplingParamsRepr};
use tenta_execution_artifact::{
    DFlashEncoding, DFlashLayout, DFlashMatrix, DFlashShape, DFlashTable, DFlashVector,
};
use tenta_pool_runtime::draft_contexts::{
    self, CONTEXT_EXTENT_BLOCKS, ContextAppend, DRAFT_BLOCK, DRAFT_REQUESTS, DraftContexts,
    DrafterBuffers, layered_shape, ring_bytes, ring_count,
};
use tenta_pool_runtime::selector::DrawnDrafts;

use super::R;
use super::gemma4::{Gemma4Part, HEAD_WINDOW_ALIGN};
use super::layered::{AngleTable, LayeredProgram, rows_view, view};
use super::muse_glimmer::{MuseGlimmerPart, muse_tilings, product_tiling};
use crate::driver::{
    Arg, Card, DeviceBuffer, DeviceView, Function, GrowableBuffer, LoadedModule, Stream,
};
use crate::emitter::kernels::dflash as dk;
use crate::emitter::kernels::q4k_token_gemm::{
    TileEpilogue, TileInput, q4k_token_gemm, q4k_token_quantize, quantize_launch_config,
    repack_q4k_runs, tile_launch_config,
};
use crate::emitter::kernels::{elementwise, greedy_pick, rms_norm, rotary, top_candidates};
use crate::engine::{EngineError, StepRow, e, f, fail, held, load_kernel, target_of};
use crate::kernel::Target;

/// **Rows the narrow `f32` capture holds at most** (a decode or verify pass's taps, [`CaptureTo::Narrow`]); a wider pass
/// captures in half into a prompt slot.
///
/// **Every `Q8_0` product of the drafter runs on the matrix unit over its rows rounded to half, whatever their count** (the
/// review of 4c2748e3a, its H3): `q8_step_gemm_f16` reads the matrix where the image holds it (each tile's codes and block
/// scales taken from the image's steps in the kernel, no second copy of the weights), as AMD's drafter runs its products
/// over half rows, and a row's bits are the same alone and beside any other rows (the card test
/// `the_product_over_the_images_steps_answers_the_tile_major_copys_bits`: 16 rows the first 16 of 80, 130 the first 130 of
/// 200). The products of at most 64 rows ran a small `f32` kernel before, so one seat's 16 rows and five seats' 80
/// computed the same row to other bits and proposed other drafts. So the narrow capture's `f32` taps are rounded to
/// half where a product reads them, the bits of the same taps captured in half.
const NARROW_CAPTURE_ROWS: u32 = 64;
/// **The vocabulary words a window of Gemma 4's drafter's head takes** (`Gemma4Part::head_rows`): the head runs over every
/// proposal row of a draft at once, a window of the vocabulary at a time, and each window's rows are picked before the
/// next window takes the logits; the host joins the windows' picks in order (`greedy_pick::join_picks`, the whole row's
/// pick bit for bit). So the head's weights are read once a draft, where pieces of 16 proposal rows read the 1.4 GB `Q8_0`
/// head copy once a piece (eight pieces, 85 ms of a 233 ms round at eight requests of fifteen proposals on the GB10,
/// 2026-12-13), and the logits take every proposal row at 8,192 words (3.9 MB) where 16 rows of the vocabulary took 16.8
/// MB. A whole number of every table's row groups (`HEAD_WINDOW_ALIGN`), and a window's logits are the whole head's
/// columns, bit for bit (`a_copied_rows_product_is_its_own_alone_and_in_every_row_count`).
const HEAD_WINDOW_WORDS: u32 = 8192;
const _: () = assert!(HEAD_WINDOW_WORDS.is_multiple_of(HEAD_WINDOW_ALIGN));

/// **The head's logits buffer of `shape`**, `(rows, words)`: every proposal row of a draft pass, at the whole vocabulary
/// where a DFlash 2 selector reads them all behind the head, else at a window of [`HEAD_WINDOW_WORDS`].
fn head_logits(shape: &DFlashShape) -> (usize, usize) {
    let proposals = DRAFT_REQUESTS * shape.block_size.saturating_sub(1);
    let vocabulary = shape.vocabulary as usize;
    if shape.selector.is_some() {
        (proposals, vocabulary)
    } else {
        (proposals, vocabulary.min(HEAD_WINDOW_WORDS as usize))
    }
}

/// **The window of the vocabulary a draft's head takes over `read` proposal rows**: as many words as the logits buffer
/// ([`head_logits`]) holds for those rows, a whole number of `HEAD_WINDOW_ALIGN`, at least [`HEAD_WINDOW_WORDS`] and at most
/// the vocabulary. A draft of fewer rows than the buffer's reads the head in fewer, wider windows: a launch of the head's
/// products covers a window's words a row of a lane, so a narrow window leaves the card idle. Gemma 4 12B's lone draft of
/// fifteen rows took 32 windows of 8,192 words, 64 blocks a launch on the 3090's 82 SMs, 147 to 183 us a launch (175 GB/s
/// of the head's `Q6_K` rows), 20 ms of a 33 ms round (Nsight, 2026-12-16); its windows are now four of 65,536 words.
/// Every window's logits are the whole head's columns and the windows' picks join to the whole row's
/// (`greedy_pick::join_picks`), so a window's width changes no proposal; the picks it writes are no more than
/// [`head_pick_bytes`] prices, since a window is never narrower than the buffer's and `read` never more than its rows.
fn head_window(shape: &DFlashShape, read: usize) -> u32 {
    let (rows, words) = head_logits(shape);
    let align = HEAD_WINDOW_ALIGN as usize;
    let held = rows.saturating_mul(words) / read.max(1) / align * align;
    let window = held.max(words).min(shape.vocabulary as usize);
    u32::try_from(window).unwrap_or(u32::MAX)
}

/// **The head's pick records of `shape`**: a proposal row's for each window of the vocabulary.
fn head_pick_bytes(shape: &DFlashShape) -> usize {
    let (rows, words) = head_logits(shape);
    rows * (shape.vocabulary as usize).div_ceil(words.max(1)) * PICK_RECORD_BYTES
}
/// **The prompt passes whose appends wait for the drafter's next use at most** (module doc): a slot each, its six taps in half
/// precision, its positions and its append items (66 MB a slot at Gemma 4 31B's 1,024-row prompt pass). Eight hold a prompt
/// of 8,192 positions whole; a longer prompt appends its oldest waiting pass before each pass past the eighth. **The slots
/// lie in one reserved region** ([`slot_parts`]): the first is mapped at the attach and held beside the drafter's buffers;
/// beside a target under the one byte budget every other is a record of `P`, mapped when a pass takes it and given back by
/// the room road's give of the drafter's spare extents, and a pass that finds none mapped and none the budget maps appends
/// its oldest waiting pass first, as a pass that finds every slot taken does (2026-12-11: the seven took 472 MB of the 618
/// the one-card 31B's default start lacked for its drafter). Beside a target with no budget every slot is mapped at the
/// attach.
const DEFERRED_PROMPT_PASSES: usize = 8;
/// The bytes of the append items of one append (32 bytes an item): every layer's keys and values of up to 256 block
/// segments.
const ITEMS_BYTES: usize = 256 << 10;
/// Bytes of one pick record.
const PICK_RECORD_BYTES: usize = std::mem::size_of::<tenta_device::plugin::repr::GreedyPickRepr>();
/// **A layer's append items** ([`LayeredDrafter::items`]): its first key item and its count (its value items follow).
type LayerItems = (usize, usize);
/// **The draft pass's record sets**: the full layers' (each seat's row of the table) and the sliding layers' (each seat's
/// ring row), one after the other.
const RECORD_GROUPS: usize = 2;

/// The dense token head is shared by the solo and grouped Muse programs.
fn check_group(shape: &DFlashShape, products: DrafterProducts, ranks: usize) -> R<()> {
    if ranks <= 1 || !(products.token_head || products.token_projections()) {
        return Ok(());
    }
    crate::tp::admit_ranks(ranks)?;
    if !shape.kv_heads.is_multiple_of(ranks) {
        return Err(refused(
            "a grouped Muse drafter needs whole, unreplicated key-head shares",
        ));
    }
    if !(products.token_head
        && products.token_projections()
        && !shape.has_layer_windows()
        && shape
            .selector
            .is_some_and(|s| s.rank > 0 && s.top_k == top_candidates::CANDIDATES)
        && shape.radius >= shape.block_size.saturating_sub(1)
        && draft_contexts::shared_drafter_shape(&layered_shape(shape).0))
    {
        return Err(refused(
            "grouped Muse Glimmer requires a sliding Q4_K DFlash 2 drafter with a top-16 selector",
        ));
    }
    Ok(())
}

fn refused(message: impl Into<String>) -> EngineError {
    EngineError(message.into())
}

/// The refusal of a drafter whose heads or feed-forward do not divide over a group of `ranks`.
fn undivided(shape: &DFlashShape, ranks: usize) -> String {
    format!(
        "the drafter's {} query heads, {} key heads and {}-wide feed-forward do not divide over {ranks} cards",
        shape.heads, shape.kv_heads, shape.hidden_dim
    )
}

/// **How a drafter's products meet their activations** (ADR-0012 amendment of 2026-12-19): how its projections are
/// resident (interleaved `Q8_0`, or a GGUF drafter's `Q4_K` blocks repacked at the attach as the per-token INT8 tile's
/// one-run planes, `repack_q4k_runs` over the shared load rule `tenta_quant::q4_k_plane_runs`), and whether the target's
/// head reads a draft's proposal rows as per-token INT8 codes (Muse Glimmer's untied `Q4_K` head on the token tile), so the
/// drafter keeps those codes beside its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrafterProducts {
    pub projections: DFlashEncoding,
    pub token_head: bool,
}

impl DrafterProducts {
    /// Interleaved `Q8_0` projections beside a head that reads `f32` rows: Gemma 4's and the stream program's drafters.
    pub const Q8: Self = Self {
        projections: DFlashEncoding::Q8_0,
        token_head: false,
    };

    /// **Muse Glimmer's drafter** with projections resident as `projections` (Meta's INT4 GGUF's `Q4_K`, the BF16
    /// assistant's `Q8_0`): the program's head reads per-token codes either way.
    #[must_use]
    pub const fn muse_glimmer(projections: DFlashEncoding) -> Self {
        Self {
            projections,
            token_head: true,
        }
    }

    /// Whether the projections are `Q4_K` planes on the per-token INT8 tile.
    const fn token_projections(self) -> bool {
        matches!(self.projections, DFlashEncoding::Q4K)
    }

    /// **The per-token codes the drafter keeps** (`q4k_token_quantize`'s layouts), `(rows, columns)`: a `Q4_K` drafter's
    /// widest product input at the most rows a product takes (an append's or a draft's), else the head's proposal rows of
    /// the drafter's width; `None` for a drafter that keeps none.
    fn token_rows(self, shape: &DFlashShape, appended: usize) -> Option<(usize, usize)> {
        if self.token_projections() {
            let widest = shape
                .model_dim
                .max(shape.hidden_dim)
                .max(shape.query_width());
            Some((appended, widest))
        } else if self.token_head {
            Some((
                DRAFT_REQUESTS * shape.block_size.saturating_sub(1),
                shape.model_dim,
            ))
        } else {
            None
        }
    }
}

/// **The bytes of `rows` per-token INT8 rows of `columns`**: the codes, their runs' sums and their scales.
const fn token_bytes((rows, columns): (usize, usize)) -> [usize; 3] {
    [rows * columns, rows * (columns / 256) * 4, rows * 4]
}

/// **What the drafter's attach allocates on its card besides its image**, for the card's share of the drafter (`shape`:
/// the whole drafter on one card, a rank's heads and feed-forward on a tensor group, `DrafterShare`) and a target of
/// passes of `rows` rows over a served window of `window` positions: the shared table's buffers (`DrafterBuffers`), the
/// normed keys and queries, the block table, the seats' records, the append items, the positions, the
/// ids and the half staging of the products on the matrix unit, and on the card that runs the head (`head`: one card,
/// a group's rank zero) the logits and the picks. The pool's two
/// arenas a layer (a full layer's over the pool, a sliding layer's over the rings, [`arena_reserved`]) are in it only where
/// `contexts_in_p` is not: under the one byte budget every extent of them is a record of the card's `P`, mapped as a
/// promised seat's context or ring takes it ([`LayeredDrafter::draw_contexts_on`]).
#[must_use]
pub fn drafter_buffer_sizes(
    shape: &DFlashShape,
    products: DrafterProducts,
    (seats, rows, window): (usize, usize, usize),
    (contexts_in_p, head): (bool, bool),
) -> Vec<u64> {
    let (layered, _) = layered_shape(shape);
    let shape = &layered;
    let b = DrafterBuffers::of(shape, rows, narrow_rows(rows));
    let block = shape.block_size;
    let draft_rows = DRAFT_REQUESTS * block;
    let rings = ring_count(shape, seats);
    let appended = rows.max(draft_rows);
    let row_entries = draft_contexts::geometry_blocks(window, 1)
        + tenta_cache::capacity::BlockTable::SLACK_ENTRIES;
    let mut sizes = Vec::new();
    if !contexts_in_p {
        let whole = b
            .arena
            .min(context_reservation(seats, window, shape.kv_width()));
        for window in &shape.windows {
            let arena = arena_reserved(shape, whole, window.is_some().then_some(rings)) as u64;
            sizes.extend([arena, arena]);
        }
    }
    // the prompt slots' spans (the six taps in half, the positions, the items): the first held, every other a record of
    // `P` where the contexts are (mapped at the attach beside a target with no budget)
    let slots_held = if contexts_in_p {
        1
    } else {
        DEFERRED_PROMPT_PASSES
    };
    sizes.extend(std::iter::repeat_n(
        slot_parts(shape, rows).2 as u64,
        slots_held,
    ));
    sizes.extend(
        [
            b.capture,
            b.accumulated,
            b.part,
            b.key,
            b.value,
            b.hidden,
            b.normed.max(rows * shape.model_dim * 4),
            b.query,
            b.attended,
            b.projected,
            b.gate,
            b.up,
            // the normed keys, the normed queries, the gated product's rows
            appended * shape.kv_width() * 4,
            draft_rows * shape.query_width() * 4,
            draft_rows * shape.hidden_dim * 4,
            // the proposal rows, the ids, the positions, the records, the items
            DRAFT_REQUESTS * (block - 1) * shape.model_dim * 4,
            draft_rows * 4,
            appended * 4,
            RECORD_GROUPS * DRAFT_REQUESTS * dk::DFLASH_PAGED_RECORD_WORDS as usize * 4,
            ITEMS_BYTES,
        ]
        .into_iter()
        .map(|bytes| bytes as u64),
    );
    // the head's logits and picks
    if head {
        sizes.extend([
            (head_logits(shape).0 * head_logits(shape).1 * 4) as u64,
            head_pick_bytes(shape) as u64,
        ]);
        // the words a draft never proposes (`TFDFSH05`), masked in the head's windows
        if !shape.never_proposed.is_empty() {
            sizes.push((shape.never_proposed.len() * 4) as u64);
        }
    }
    // a DFlash 2 drafter's convolutions (the coefficients and the convolved rows) and selector (its projected rows and
    // the candidates' ids and scores), none for a drafter without them
    for bytes in [
        b.conv_kernels,
        b.convolved,
        if head { b.selector_hidden } else { 0 },
    ] {
        if bytes > 0 {
            sizes.push(bytes as u64);
        }
    }
    if head && b.candidates > 0 {
        sizes.extend([(b.candidates / 2) as u64; 2]);
    }
    // the half rows of the products on the matrix unit (which read the image's own steps)
    sizes.push(b.tile as u64);
    // the per-token INT8 codes of a `Q4_K` drafter's products or of a head that reads codes
    if let Some(token) = products.token_rows(shape, appended) {
        sizes.extend(token_bytes(token).map(|bytes| bytes as u64));
    }
    // One row including the slack entry. [`drafter_allocations`] counts all seat and ring rows.
    sizes.push((row_entries * 4) as u64);
    sizes
}

/// **The device bytes a layered drafter (Gemma 4's, Muse Glimmer's) takes on an NVIDIA card**: rank `rank`'s share of a group of `ranks` (one card:
/// rank 0 of 1, the whole drafter; `DrafterShare`), its image's card part and every buffer its attach cuts
/// ([`drafter_buffer_sizes`], the head's on rank zero) at what the card's allocations take (`held::held_bytes`),
/// for a target of `seats` seats and passes of `rows` rows over a window of `window` positions on an `integrated` card or
/// not, its context pool left out where `contexts_in_p` (the one byte budget).
///
/// # Errors
/// A shape whose layout the image refuses, or a drafter that does not divide over the group.
pub fn drafter_device_bytes(
    shape: &DFlashShape,
    products: DrafterProducts,
    (seats, rows, window): (usize, usize, usize),
    (rank, ranks): (usize, usize),
    integrated: bool,
    contexts_in_p: bool,
) -> R<u64> {
    let sizes = drafter_allocations(
        shape,
        products,
        (seats, rows, window),
        (rank, ranks),
        contexts_in_p,
    )?;
    Ok(held::held_bytes(sizes, integrated)
        + drafter_table_registration_bytes(shape, window, integrated))
}

/// **The host bytes a card's drafter's two rotary tables take** (cosine and sine of every position a draft over a window
/// of `window` positions reaches, `f32`): mapped host memory the card reads in place (the target's angle tables' road,
/// ADR-0067 amendment of 2026-12-08), held by every rank of a group alike. The same for a rank's share, whose heads keep
/// the shape's width.
#[must_use]
pub fn drafter_table_bytes(shape: &DFlashShape, window: usize) -> u64 {
    2 * table_bytes(shape, window) as u64
}

/// One rotary table's bytes at `window` positions.
fn table_bytes(shape: &DFlashShape, window: usize) -> usize {
    (window + 2 * DRAFT_BLOCK) * shape.head_dim / 2 * 4
}

/// **What the page tables of the two rotary tables' registration can take on a discrete card**
/// (`runtime_overhead::registration_growth_bytes`; a one-memory device charges its mappings by the host's rule): every
/// card of the process pays for them.
pub(crate) fn drafter_table_registration_bytes(
    shape: &DFlashShape,
    window: usize,
    integrated: bool,
) -> u64 {
    if integrated {
        return 0;
    }
    let table = table_bytes(shape, window) as u64;
    crate::plugin::runtime_overhead::registration_growth_bytes([table, table])
}

/// **Every allocation a drafter's attach cuts on its card** ([`drafter_device_bytes`]'s, before the card's
/// granule): the buffers of [`drafter_buffer_sizes`], the block table at its rows (every seat's, then every
/// ring's) and the image's card part. A program that holds its own buffers for the drafter adds them to these.
///
/// # Errors
/// A shape whose layout the image refuses, or a drafter that does not divide over the group.
pub(crate) fn drafter_allocations(
    shape: &DFlashShape,
    products: DrafterProducts,
    (seats, rows, window): (usize, usize, usize),
    (rank, ranks): (usize, usize),
    contexts_in_p: bool,
) -> R<Vec<u64>> {
    check_group(shape, products, ranks)?;
    let (layered, _) = layered_shape(shape);
    let share = crate::engine::DrafterShare::of(&layered, rank, ranks)
        .ok_or_else(|| refused(undivided(shape, ranks)))?;
    let shape = share.shape();
    let layout = DFlashLayout::with_projections(shape, products.projections).map_err(fail)?;
    if ranks > 1 && products.token_head {
        if !dk::dflash_paged_attention_fits(shape.heads as u32, shape.kv_heads as u32) {
            return Err(refused(
                "the drafter's rank-local attention group does not fit",
            ));
        }
        let whole = DFlashLayout::with_projections(&layered, products.projections).map_err(fail)?;
        share.copies(&whole, &layout)?;
    }
    let mut sizes = drafter_buffer_sizes(
        shape,
        products,
        (seats, rows, window),
        (contexts_in_p, rank == 0),
    );
    // the table holds every seat's row, then every ring's
    if let Some(table) = sizes.last_mut() {
        *table = (*table).saturating_mul((seats.max(1) + ring_count(shape, seats)) as u64);
    }
    sizes.push(layout.device_bytes() as u64);
    Ok(sizes)
}

/// Virtual address space for one full layer's keys or values. The target can join
/// the ledger after the drafter attaches, so reserve the reach of
/// [`DraftContexts::size_by_need`] including the block read past the pool.
/// This reservation does not map memory.
fn context_reservation(seats: usize, window: usize, kv_width: usize) -> usize {
    let blocks = draft_contexts::geometry_blocks(window, seats.max(1))
        .min(draft_contexts::DRAFT_POOL_MOST_BLOCKS);
    draft_contexts::extent_bytes(kv_width, blocks + 1)
}

/// Switch an idle drafter to the target's ledger before releasing any maps.
/// Even a drafter with only sliding layers needs the logical table for
/// `plan_append` and `can_draft`. The table's row stride and the rings' offsets
/// depend on the served geometry, independent of how many blocks it may issue.
fn prepare_context_backing(contexts: &mut DraftContexts, ledgered: bool) -> R<()> {
    if (0..contexts.seats()).any(|seat| contexts.held(seat).is_some())
        || contexts.ring_held_extents() != (0, 0)
    {
        return Err(refused(
            "a drafter with a held context cannot change its backing",
        ));
    }
    if !ledgered {
        // Only a new drafter can attach without a ledger. Never turn the
        // enlarged logical pool into an unbudgeted physical allocation.
        if contexts.extent_blocks().is_some() {
            return Err(refused("a ledger-backed drafter cannot map its whole pool"));
        }
        return Ok(());
    }
    // A published table block also refuses the resize before any change.
    contexts.size_by_need().map_err(fail)?;
    contexts
        .back_in_extents(CONTEXT_EXTENT_BLOCKS)
        .map_err(fail)?;
    let rings: Vec<usize> = (0..contexts.ring_pool_extents()).collect();
    contexts.ring_given_back(&rings).map_err(fail)
}

/// **An arena's reservation**: a full layer's keys (or values) over the pool (`arena` bytes), a sliding layer's over its
/// `rings` rings (`Some`, `draft_contexts::ring_count`: the sliding layers keep only their window), in whole extents of
/// [`CONTEXT_EXTENT_BLOCKS`] blocks of the shape's key row (the attach's own extent).
fn arena_reserved(shape: &DFlashShape, arena: usize, rings: Option<usize>) -> usize {
    let kv_width = shape.kv_width();
    let bytes = rings.map_or(arena, |rings| rings * ring_bytes(kv_width));
    let extent = context_extent_bytes(kv_width);
    bytes.div_ceil(extent) * extent
}

/// The bytes of one extent of one arena at a key row of `kv_width`, half precision (the shared definition at
/// [`CONTEXT_EXTENT_BLOCKS`] blocks, which this drafter's rings' pool is backed in).
const fn context_extent_bytes(kv_width: usize) -> usize {
    draft_contexts::extent_bytes(kv_width, CONTEXT_EXTENT_BLOCKS)
}

/// **The bytes of `P` one drafting seat's ring takes on this drafter** (the host's ask beside the seat's promise, and what
/// [`LayeredDrafter::record_bytes_wanted`] charges a whole ring): the shared packed rings' figure
/// (`draft_contexts::packed_ring_seat_record_bytes`) over the shape the drafter is cut by ([`layered_shape`]) at the
/// extents its rings' pool is backed in ([`CONTEXT_EXTENT_BLOCKS`]); Muse Glimmer's 62,914,560 bytes. `None` for a drafter
/// with a full layer (Gemma 4's contexts are promised with their seat's blocks).
#[must_use]
pub fn layered_seat_ring_record_bytes(shape: &DFlashShape) -> Option<u64> {
    draft_contexts::packed_ring_seat_record_bytes(&layered_shape(shape).0, CONTEXT_EXTENT_BLOCKS)
}

/// **A drafter replaced whole or not at all** (the review of 4c2748e3a, its H1): `built` is the new drafter, built while
/// the one in `slot` still stands. A refusal leaves `slot` and the recorded graphs as they were, so the host's restored
/// link names the drafter the engine still holds and every graph still names live buffers; a drafter built first drops
/// the recorded graphs (`invalidate`: they name the old drafter's buffers), then takes the slot, which drops the old one
/// last. Every engine that attaches a [`LayeredDrafter`] replaces it here (the dense engine's, the `Stream` engine's).
///
/// # Errors
/// `built`'s refusal.
pub(crate) fn replace_whole<T>(
    built: R<T>,
    invalidate: impl FnOnce(),
    slot: &mut Option<T>,
) -> R<()> {
    let built = built?;
    invalidate();
    *slot = Some(built);
    Ok(())
}

/// **A replacement's peak admitted before any effect** (the review of 4c2748e3a, its H1, and the coordinator's ruling of
/// 2026-12-19): [`replace_whole`] builds the new drafter while the old one stands, so for that while the card holds both.
/// The old one's bytes are held already, so the new one's (`new_bytes`, the host's own price of it) must fit `room`, what
/// the card and its budget leave beside the old one ([`replacement_room`]); a first attach (`replacing` false) was priced
/// by the host's plan and is not asked. A refusal is named and nothing has moved: the old drafter, its graphs and the
/// host's link stand.
///
/// # Errors
/// A replacement whose new drafter does not fit beside the old one.
pub(crate) fn replacement_fits(replacing: bool, new_bytes: u64, room: u64) -> R<()> {
    if !replacing || new_bytes <= room {
        return Ok(());
    }
    Err(refused(format!(
        "a drafter replaced while another is attached is built beside it: the new drafter's {new_bytes} B do not fit \
         the {room} B the card and its budget leave beside the old one; detach the old drafter first"
    )))
}

/// **The room a replacement is built in**: the card's free memory, and under the one byte budget (`ledger`) no more than
/// the budget still admits, so the new drafter takes no byte `P` was promised.
///
/// # Errors
/// A driver refusal of the card's free memory.
pub(crate) fn replacement_room(
    card: &Card,
    ledger: Option<&Arc<tenta_cache::device_ledger::Account>>,
) -> R<u64> {
    let free = card.measured_free_memory().map_err(fail)?;
    Ok(ledger.map_or(free, |account| free.min(account.free())))
}

/// **The rows the `f32` capture holds**: a pass of at most [`NARROW_CAPTURE_ROWS`] rows that is not a prompt's captures
/// there; every other pass captures in half into a prompt slot.
fn narrow_rows(rows: usize) -> usize {
    rows.min(NARROW_CAPTURE_ROWS as usize)
}

/// Bytes of one prompt slot's capture: the six taps of `rows` rows in half precision.
fn slot_capture_bytes(shape: &DFlashShape, rows: usize) -> usize {
    shape.target_layers.len() * rows * shape.model_dim * 2
}

/// **One prompt slot's place in the slots' region** at `rows` capture rows: its taps from the slot's first byte, then its
/// positions and its items each at a 256-byte boundary (`(positions, items, span)`), the span rounded to the 2 MiB a
/// slot is mapped in, so a slot maps whole and no two share a granule.
fn slot_parts(shape: &DFlashShape, rows: usize) -> (usize, usize, usize) {
    let positions = slot_capture_bytes(shape, rows).next_multiple_of(256);
    let items = (positions + rows * 4).next_multiple_of(256);
    (
        positions,
        items,
        (items + ITEMS_BYTES).next_multiple_of(SLOT_GRANULE),
    )
}

/// The granule a prompt slot's span is rounded to: the card's growable granule (2 MiB on every NVIDIA card this backend
/// runs), a slot's region rounded to the card's own where it is larger.
const SLOT_GRANULE: usize = 2 << 20;

/// The drafter's kernels, loaded for its card's target.
struct DrafterKernels {
    _modules: Vec<Arc<LoadedModule>>,
    /// Every `Q8_0` product, one road at every row count ([`NARROW_CAPTURE_ROWS`]; the hybrid engine's drafter shares it).
    products: crate::half_products::HalfProducts,
    append: Function,
    attention: Function,
    copy: Function,
    rms: Function,
    rotary: Function,
    add: Function,
    silu: Function,
    /// The words a draft never proposes written out of a head window ([`dk::dflash_mask_words_f32`]).
    mask: Function,
    /// A DFlash 2 drafter's two-tap convolution and its selector's top candidates (`None` for a drafter without them).
    conv: Option<Function>,
    top: Option<Function>,
    /// **The per-token INT8 road** (`None` for a drafter that keeps no codes): the quantiser and the plain tile reading
    /// codes at each of Muse Glimmer's tilings on the card's target (`muse_tilings`, every tiling the same bits).
    token: Option<TokenKernels>,
}

/// The per-token INT8 quantiser and the plain codes tile at each tiling.
struct TokenKernels {
    quantize: Function,
    tiles: Vec<((u32, usize), Function)>,
    /// The card's target: the tiling a product of a row count runs (`product_tiling`).
    target: Target,
}

impl DrafterKernels {
    fn load(card: &Arc<Card>, shape: &DFlashShape, tokens: bool) -> R<Self> {
        let t = target_of(card)?;
        let mut keep = Vec::new();
        let token = if tokens {
            let quantize = load_kernel(card, e(q4k_token_quantize(t))?, &mut keep)?;
            let tiles = muse_tilings(t)
                .into_iter()
                .map(|(row_tiles, groups)| {
                    let kernel =
                        q4k_token_gemm(t, row_tiles, groups, TileEpilogue::Plain, TileInput::Codes);
                    Ok((
                        (row_tiles, groups),
                        load_kernel(card, e(kernel)?, &mut keep)?,
                    ))
                })
                .collect::<R<Vec<_>>>()?;
            Some(TokenKernels {
                quantize,
                tiles,
                target: t,
            })
        } else {
            None
        };
        let conv = if shape.has_convolutions() {
            Some(load_kernel(card, e(dk::dflash_conv_f32(t))?, &mut keep)?)
        } else {
            None
        };
        let top = if shape.selector.is_some() {
            Some(load_kernel(
                card,
                e(top_candidates::top_candidates_f32(t))?,
                &mut keep,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv,
            top,
            token,
            products: crate::half_products::HalfProducts::load(card, &mut keep)?,
            append: load_kernel(card, e(dk::dflash_append_many_f16(t))?, &mut keep)?,
            attention: load_kernel(
                card,
                e(dk::dflash_paged_attention_f16(
                    t,
                    dk::dflash_paged_heads_a_block(shape.heads as u32, shape.kv_heads as u32),
                ))?,
                &mut keep,
            )?,
            copy: load_kernel(card, e(dk::copy_f32(t))?, &mut keep)?,
            rms: load_kernel(card, e(rms_norm::rms_norm_f32(t))?, &mut keep)?,
            rotary: load_kernel(card, e(rotary::rotary_f32(t))?, &mut keep)?,
            add: load_kernel(card, e(elementwise::residual_add_f32(t))?, &mut keep)?,
            silu: load_kernel(card, e(elementwise::silu_gate_f32(t))?, &mut keep)?,
            mask: load_kernel(card, e(dk::dflash_mask_words_f32(t))?, &mut keep)?,
            _modules: keep,
        })
    }
}

/// **A prompt slot** ([`DEFERRED_PROMPT_PASSES`]): what one waiting append reads.
struct PromptSlot {
    /// The six taps of the pass, `[tap][capture rows][model_dim]` half precision.
    capture: DeviceBuffer,
    positions: DeviceBuffer,
    items: DeviceBuffer,
}

/// **Where the pass being queued captures its taps** ([`LayeredDrafter::before_pass`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureTo {
    /// The `f32` capture ([`Work::capture`]): a pass of at most [`NARROW_CAPTURE_ROWS`] rows that is not a prompt's.
    Narrow,
    /// Prompt slot `slot` in half precision; `waits` an append that waits for the drafter's next use (a prompt pass's).
    Slot { slot: usize, waits: bool },
    /// **A narrow pass's `f32` taps packed in prompt slot `slot` from its `f32` row `row`** (a waiting narrow append's,
    /// copied there from the narrow capture behind its pass): each tap at the slot's tap stride, `row` rows in.
    Packed { slot: usize, row: usize },
    /// **Nowhere**: a prompt pass whose every seat is left out of drafting (`DraftContexts::leave_out`) captures nothing
    /// and takes no slot, so a long prompt that drafts nothing maps no slot out of `P` beside its staging windows.
    Nothing,
}

/// **An append that waits for the drafter's next use**: its slot (whose positions and items are on the card), its first
/// `f32` row there for a narrow pass's ([`CaptureTo::Packed`], its positions as many rows in; a prompt pass's half rows
/// from row zero), its rows, each layer's items ([`LayeredDrafter::items`], counted from the slot's first item) and the
/// seats it writes.
struct WaitingAppend {
    slot: usize,
    packed: Option<usize>,
    rows: usize,
    spans: Vec<LayerItems>,
    seats: Vec<usize>,
    /// The items as put, and the byte of the slot's items they begin at.
    items: (Vec<u8>, usize),
    /// The seat each full and each ring segment writes, in the items' order ([`LayeredDrafter::items`]).
    segment_seats: (Vec<usize>, Vec<usize>),
    /// **The seats let go while the append waits** beside seats that still hold their contexts: their segments' items
    /// write no row when it is queued, since their blocks went back with their contexts.
    dropped: Vec<usize>,
}

/// **What [`LayeredDrafter::append`] staged inside its uploads**: the plan, each layer's items and the items, the seat of
/// each segment, the seats, and where a narrow pass waits packed.
struct StagedAppend {
    planned: Vec<ContextAppend>,
    spans: Vec<LayerItems>,
    items: Vec<u8>,
    segment_seats: (Vec<usize>, Vec<usize>),
    seats: Vec<usize>,
    packed: Option<(usize, usize, usize)>,
}

/// The drafter's pass buffers.
struct Work {
    /// The six taps of a narrow pass ([`CaptureTo::Narrow`]), `[tap][narrow rows][model_dim]` `f32`.
    capture: DeviceBuffer,
    /// The half rows of an append's products on the matrix unit.
    half: DeviceBuffer,
    accumulated: DeviceBuffer,
    part: DeviceBuffer,
    normed: DeviceBuffer,
    key: DeviceBuffer,
    value: DeviceBuffer,
    key_normed: DeviceBuffer,
    hidden: DeviceBuffer,
    query: DeviceBuffer,
    query_normed: DeviceBuffer,
    attended: DeviceBuffer,
    projected: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    activated: DeviceBuffer,
    compact: DeviceBuffer,
    ids: DeviceBuffer,
    positions: DeviceBuffer,
    records: DeviceBuffer,
    items: DeviceBuffer,
    /// The head's logits and picks, on the card that runs the head (one card, a group's rank zero).
    head: Option<HeadWork>,
    /// A DFlash 2 drafter's convolution buffers and selector buffers (`None` for a drafter without them).
    conv: Option<ConvWork>,
    selector: Option<SelectorWork>,
    /// **The per-token INT8 codes** of a product's input (`None` for a drafter that keeps none, [`DrafterProducts`]).
    token: Option<TokenWork>,
}

/// **Per-token INT8 rows on the card** (`q4k_token_quantize`'s layouts): the codes, their runs' sums and their scales,
/// for at most `rows` rows of at most `columns`.
struct TokenWork {
    codes: DeviceBuffer,
    sums: DeviceBuffer,
    scales: DeviceBuffer,
    rows: usize,
    columns: usize,
}

/// **A DFlash 2 drafter's convolution buffers**: each draft row's coefficients and the convolved rows.
pub(crate) struct ConvWork {
    coef: DeviceBuffer,
    out: DeviceBuffer,
}

/// **A DFlash 2 drafter's selector**: the projected proposal rows, the top candidates' ids and scores of each proposal
/// row, and its two codebooks on the host (`BF16` `[vocabulary, rank]` each), which the walk of the paths reads.
pub(crate) struct SelectorWork {
    pub(crate) selected: DeviceBuffer,
    pub(crate) indices: DeviceBuffer,
    pub(crate) values: DeviceBuffer,
    pub(crate) predecessor: Vec<u8>,
    pub(crate) successor: Vec<u8>,
}

/// **The buffers of the head of a draft**: its logits and its pick records.
struct HeadWork {
    logits: DeviceBuffer,
    picks: DeviceBuffer,
}

/// **A draft pass's launch** ([`LayeredDrafter::prepare_draft`]): its requests, the block of each and each layer's append
/// items of the blocks' keys and values.
pub(crate) struct DraftLaunch {
    requests: usize,
    block: usize,
    spans: Vec<LayerItems>,
}

impl DraftLaunch {
    /// The rows of the pass: a block a request.
    pub(crate) const fn rows(&self) -> u32 {
        (self.requests * self.block) as u32
    }
}

/// **Gemma 4's drafter on one NVIDIA card**: its image, its kernels, its context pool and its pass buffers; on a rank of
/// a tensor group, the rank's share of them (`DrafterShare`, vLLM's layout: its query heads and the key heads they read,
/// its steps of the feed-forward, its key heads' contexts and rings), every layer's output and down products partial sums
/// the group's exchange adds.
pub(crate) struct LayeredDrafter {
    /// The card's share of the drafter's shape (the whole shape on one card), as the shared plan cuts it
    /// ([`layered_shape`]: a non-causal drafter's radius as every layer's window).
    shape: DFlashShape,
    /// **Whether its windowed layers are non-causal** ([`layered_shape`]): their rows see the block's later rows too
    /// (`dflash_paged_attention_f16`'s mode 2).
    non_causal: bool,
    layout: DFlashLayout,
    image: DeviceBuffer,
    kernels: DrafterKernels,
    /// **The words a draft never proposes** (the shape's, ADR-0016 amendment of 2026-12-16) on the card as `u32`, and
    /// their count: masked out of every head window before its pick. `None` where the shape names none.
    never_proposed: Option<(DeviceBuffer, u32)>,
    /// The rotary tables, mapped host memory the card reads in place ([`drafter_table_bytes`]).
    cos: AngleTable,
    sin: AngleTable,
    /// The positions the rotary tables reach.
    table_positions: usize,
    /// Each layer's keys and values, `[blocks + 1][16][kv_width]` half precision (a sliding layer's `[ring blocks][16]
    /// [kv_width]`): views of [`Self::arenas`].
    keys: Vec<DeviceBuffer>,
    values: Vec<DeviceBuffer>,
    /// **Whether each layer is a sliding one**: its keys and values are rings (`DraftContexts::ring_windows`), backed by
    /// the rings' extents and read through a seat's ring row.
    windowed: Vec<bool>,
    /// **Every layer's keys then its values, reserved whole and mapped an extent at a time** ([`CONTEXT_EXTENT_BLOCKS`]), in
    /// two groups: the full layers' over the pool and the sliding layers' over the rings. Each extent a record of the
    /// card's `P` where the target is under the one byte budget ([`Self::draw_contexts_on`]), the extent of the block past
    /// the pool mapped there with the pool's last; the whole pool and every ring mapped beside a target with no budget.
    arenas: Vec<GrowableBuffer>,
    /// The bytes of one extent of one arena.
    extent_bytes: usize,
    /// The account of a pool mapped whole (no budget): what it holds, as the drafter's other buffers are counted.
    whole_pool: Vec<tenta_cache::device_ledger::Account>,
    /// Whether a refused extent was told on stderr since the last one mapped (one line a shortage).
    told_short: bool,
    /// The context pool's table on the card and its mirror on the host (the append places its segments by it).
    table: DeviceBuffer,
    mirror: Vec<u8>,
    /// **The shared bookkeeping**: the pool's table and every seat's figures.
    contexts: DraftContexts,
    /// The rows one capture holds (the target's widest pass).
    capture_rows: usize,
    work: Work,
    /// The prompt slots (each part an alias into `slot_region`), and where the pass being queued captures.
    slots: Vec<PromptSlot>,
    capture_to: CaptureTo,
    /// **The region the prompt slots lie in**, one slot each `slot_stride` bytes: the first mapped from the attach, every
    /// other mapped as a pass takes it ([`DEFERRED_PROMPT_PASSES`]).
    slot_region: GrowableBuffer,
    slot_stride: usize,
    /// **The slot a prompt pass cut at a layer's end captures into** (ABI 80) from its first segment to its last: no
    /// other pass captures or packs there meanwhile.
    held: Option<usize>,
    /// **The appends that wait for the drafter's next use**, in the order they were planned.
    waiting: std::collections::VecDeque<WaitingAppend>,
    /// **The draw each seat drafts under** and its last walk's records (ABI 46), of a drafter that selects its paths.
    drawn: DrawnDrafts,
    /// **Whether the narrow pass being queued waits** ([`Self::before_pass`]: no seat of it asked a draft), and the slot the
    /// narrow passes pack into with its next free `f32` row and item byte.
    defer: bool,
    packing: Option<(usize, usize, usize)>,
    /// **Each seat's verify run on the card**: the position its run began at, for its commit.
    verifying: HashMap<usize, usize>,
    /// **The seats that asked a draft since their context began** (a step from position zero, a release or a start
    /// clears one): a seat that has not and rides a chained step lets its context go at once
    /// ([`Self::chained_step_lets_go`], the shared `draft_contexts::chained_step_lets_go`).
    asked_once: std::collections::HashSet<usize>,
    /// **The seats the host's gate let go** (ABI 86's `let_go_drafting`, the review of 736e5e318): no draft of theirs is
    /// asked, made beside another seat's ask or made ahead, and a draft kept for one answers nothing
    /// ([`plan_leaving_out`]), whatever the shared bookkeeping still holds of a seat a copy in flight pins, until the seat's
    /// next request's first promise takes it in ([`Self::take_in_let_go`]).
    let_go: std::collections::HashSet<usize>,
    _small: Option<crate::driver::GrowableBuffer>,
    _accounts: Vec<tenta_cache::device_ledger::Account>,
}

/// A row write of the shared table: the card's table at `at` (queued on `stream` through the engine's staging, or written at
/// once without one) and the mirror.
fn write_row(
    (table, mirror): (&DeviceBuffer, &mut [u8]),
    staged: Option<(&mut crate::row_staging::RowStaging, &Stream)>,
    at: usize,
    row: &[u8],
) -> std::io::Result<()> {
    let into = mirror
        .get_mut(at..at + row.len())
        .ok_or_else(|| std::io::Error::other("a drafter table row past the table"))?;
    into.copy_from_slice(row);
    let view = table
        .view(at, row.len())
        .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
    match staged {
        Some((staging, stream)) => staging
            .put(&view, row, stream)
            .map_err(|error| std::io::Error::other(format!("{error:?}"))),
        None => view
            .write(row)
            .map_err(|error| std::io::Error::other(format!("{error:?}"))),
    }
}

impl Drop for LayeredDrafter {
    fn drop(&mut self) {
        // Slot zero belongs to the fixed drafter holding. Return only the
        // later slots through the target's account before the region drops.
        if self.slot_region.account().is_some() {
            let deferred = self.slot_stride * (DEFERRED_PROMPT_PASSES - 1);
            if let Err(error) = self.slot_region.unmap(self.slot_stride, deferred) {
                // Leave the charge outstanding if the wait or bind failed.
                eprintln!("tenta-backend-nvidia deferred_slot_unmap=refused refusal={error:?}");
            }
            self.slot_region.detach_account();
        }
    }
}

impl LayeredDrafter {
    pub(crate) fn captures_layer(&self, ordinal: usize) -> bool {
        draft_contexts::tap_index(&self.shape, ordinal).is_some()
    }

    /// **Cuts rank `rank`'s share of the drafter of a group of `ranks` on `card`** (one card: rank 0 of 1, the whole
    /// drafter) for a target of `seats` seats, passes of `rows` rows and a window of `window` positions, from the whole
    /// drafter's image laid out for `shape` (the share's matrices and vectors copied out of it here, `DrafterShare`).
    /// Rank zero holds the head's logits and picks. `products` names how the image holds its projections and whether the
    /// target's head reads codes ([`DrafterProducts`]): a `Q4_K` plane is repacked here into the token tile's one-run
    /// planes in its own place of the image (each smaller than the blocks it came from), and refused by name where a block
    /// is not one run. A group repacks the rows and columns of each rank separately.
    pub(crate) fn new(
        card: &Arc<Card>,
        shape: &DFlashShape,
        (image, products): (&[u8], DrafterProducts),
        (seats, rows, window): (usize, usize, usize),
        (rank, ranks): (usize, usize),
    ) -> R<Self> {
        check_group(shape, products, ranks)?;
        let (layered, non_causal) = layered_shape(shape);
        let shape = &layered;
        if !draft_contexts::shared_drafter_shape(shape) {
            return Err(refused(
                "the drafter is not a shape the shared plan is cut for: grouped heads of 128, a block of 2 to 16, layers \
                 of radius 2047 or no mask",
            ));
        }
        if shape.selector.is_some_and(|selector| {
            selector.top_k != top_candidates::CANDIDATES || selector.rank == 0
        }) {
            return Err(refused(
                "the drafter's selector does not rescore the top candidates' kernel's sixteen",
            ));
        }
        let whole = DFlashLayout::with_projections(shape, products.projections).map_err(fail)?;
        if image.len() < whole.device_bytes() {
            return Err(refused("the drafter's image is shorter than its layout"));
        }
        let share = crate::engine::DrafterShare::of(shape, rank, ranks)
            .ok_or_else(|| refused(undivided(shape, ranks)))?;
        let shape = share.shape();
        if !dk::dflash_paged_attention_fits(shape.heads as u32, shape.kv_heads as u32) {
            return Err(refused(format!(
                "the drafter's attention takes a group of eight query heads a key head, not {} over {}",
                shape.heads, shape.kv_heads
            )));
        }
        let layout = DFlashLayout::with_projections(shape, products.projections).map_err(fail)?;
        let copies = share.copies(&whole, &layout)?;
        let count = held::Held::open(card, held::HeldKind::Drafter);
        let image_buffer = held::drafter_alloc(card, layout.device_bytes())?;
        // A split image lists matrix copies in layout order, then vectors. Gather a
        // column cut row by row before repacking. Only one local plane is staged.
        let mut pieces = copies.iter().copied();
        let upload = |(to, from, bytes): (usize, usize, usize)| -> R<()> {
            let source = image
                .get(from..from + bytes)
                .ok_or_else(|| refused("a drafter share outside the image"))?;
            image_buffer
                .view(to, bytes)
                .map_err(fail)?
                .write(source)
                .map_err(fail)
        };
        if ranks == 1 {
            for piece in pieces.by_ref() {
                upload(piece)?;
            }
        }
        for &(kind, index, placed) in layout.matrices() {
            if placed.encoding != DFlashEncoding::Q4K {
                if ranks > 1 {
                    let mut left = placed.bytes();
                    while left > 0 {
                        let piece = pieces.next().ok_or_else(|| refused("missing Q8_0 share"))?;
                        upload(piece)?;
                        left = left
                            .checked_sub(piece.2)
                            .ok_or_else(|| refused("misaligned Q8_0 share"))?;
                    }
                }
                continue;
            }
            let mut plane = Vec::new();
            let raw = if ranks == 1 {
                &image[placed.offset..placed.offset + placed.bytes()]
            } else {
                plane.reserve_exact(placed.bytes());
                while plane.len() < placed.bytes() {
                    let (to, from, len) =
                        pieces.next().ok_or_else(|| refused("missing Q4_K share"))?;
                    if to != placed.offset + plane.len() || len > placed.bytes() - plane.len() {
                        return Err(refused("misaligned Q4_K drafter share"));
                    }
                    plane.extend_from_slice(
                        image
                            .get(from..from + len)
                            .ok_or_else(|| refused("Q4_K share outside the image"))?,
                    );
                }
                &plane
            };
            let runs = repack_q4k_runs(raw, placed.rows, placed.columns).map_err(|refusal| {
                refused(format!(
                    "the drafter's {kind:?} {index} is not a Q4_K plane of one run a block: {refusal:?}"
                ))
            })?;
            if !placed.offset.is_multiple_of(16) || runs.len() > placed.bytes() {
                return Err(refused(format!(
                    "the drafter's {kind:?} {index} does not lie where its one-run plane can be read"
                )));
            }
            image_buffer
                .view(placed.offset, runs.len())
                .map_err(fail)?
                .write(&runs)
                .map_err(fail)?;
        }
        for piece in pieces {
            upload(piece)?;
        }
        let weights = count.taken();
        let appended_rows = rows.max(DRAFT_REQUESTS * shape.block_size);
        let token_rows = products.token_rows(shape, appended_rows);
        let kernels = DrafterKernels::load(card, shape, token_rows.is_some())?;
        // the words the head never proposes, beside the head on rank zero alone
        let never_proposed = if shape.never_proposed.is_empty() || rank != 0 {
            None
        } else {
            let words: Vec<u8> = shape
                .never_proposed
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            Some((
                held::drafter_upload(card, &words)?,
                shape.never_proposed.len() as u32,
            ))
        };
        let table_positions = window + 2 * DRAFT_BLOCK;
        let (cos, sin) = rotary::rotary_table(shape.rope_base, shape.head_dim, table_positions);
        let words = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let shared = DrafterBuffers::of(shape, rows, rows);
        let (d, kv, qw) = (shape.model_dim, shape.kv_width(), shape.query_width());
        let block = shape.block_size;
        let draft_rows = DRAFT_REQUESTS * block;
        let appended = rows.max(draft_rows);
        let rings = ring_count(shape, seats);
        let alloc = |bytes: usize| held::drafter_alloc(card, bytes);
        // (each arena reserved whole and backed by none: [`Self::draw_contexts_on`] maps it; a sliding layer's at the
        // rings' size)
        let extent_bytes = context_extent_bytes(kv);
        let full = context_reservation(seats, window, kv);
        let windowed: Vec<bool> = shape.windows.iter().map(Option::is_some).collect();
        let mut arenas = Vec::with_capacity(2 * shape.layers);
        for _ in 0..2 {
            for &sliding in &windowed {
                let reserved = arena_reserved(shape, full, sliding.then_some(rings));
                arenas.push(
                    card.reserve_growable(reserved, extent_bytes)
                        .map_err(fail)?,
                );
            }
        }
        let keys: Vec<DeviceBuffer> = arenas[..shape.layers]
            .iter()
            .map(GrowableBuffer::buffer)
            .collect();
        let values: Vec<DeviceBuffer> = arenas[shape.layers..]
            .iter()
            .map(GrowableBuffer::buffer)
            .collect();
        let work = Work {
            capture: alloc(DrafterBuffers::of(shape, rows, narrow_rows(rows)).capture)?,
            half: alloc(shared.tile)?,
            accumulated: alloc(shared.accumulated)?,
            part: alloc(shared.part)?,
            normed: alloc(shared.normed.max(rows * d * 4))?,
            key: alloc(shared.key)?,
            value: alloc(shared.value)?,
            key_normed: alloc(appended * kv * 4)?,
            hidden: alloc(shared.hidden)?,
            query: alloc(shared.query)?,
            query_normed: alloc(draft_rows * qw * 4)?,
            attended: alloc(shared.attended)?,
            projected: alloc(shared.projected)?,
            gate: alloc(shared.gate)?,
            up: alloc(shared.up)?,
            activated: alloc(draft_rows * shape.hidden_dim * 4)?,
            compact: alloc(DRAFT_REQUESTS * (block - 1) * d * 4)?,
            ids: alloc(draft_rows * 4)?,
            positions: alloc(appended * 4)?,
            records: alloc(
                RECORD_GROUPS * DRAFT_REQUESTS * dk::DFLASH_PAGED_RECORD_WORDS as usize * 4,
            )?,
            items: alloc(ITEMS_BYTES)?,
            head: if rank == 0 {
                Some(HeadWork {
                    logits: alloc(head_logits(shape).0 * head_logits(shape).1 * 4)?,
                    picks: alloc(head_pick_bytes(shape))?,
                })
            } else {
                None
            },
            conv: if shape.has_convolutions() {
                Some(ConvWork {
                    coef: alloc(shared.conv_kernels)?,
                    out: alloc(shared.convolved)?,
                })
            } else {
                None
            },
            selector: match shape.selector.filter(|_| rank == 0) {
                Some(_) => {
                    let table = |kind: DFlashTable| -> R<Vec<u8>> {
                        let placed = whole.placed_table(kind).map_err(fail)?;
                        image
                            .get(placed.offset..placed.offset + placed.bytes())
                            .map(<[u8]>::to_vec)
                            .ok_or_else(|| refused("a codebook outside the image"))
                    };
                    Some(SelectorWork {
                        selected: alloc(shared.selector_hidden)?,
                        indices: alloc(shared.candidates / 2)?,
                        values: alloc(shared.candidates / 2)?,
                        predecessor: table(DFlashTable::PredecessorCodebook)?,
                        successor: table(DFlashTable::SuccessorCodebook)?,
                    })
                }
                None => None,
            },
            token: match token_rows {
                Some((rows, columns)) => {
                    let [codes, sums, scales] = token_bytes((rows, columns));
                    Some(TokenWork {
                        codes: alloc(codes)?,
                        sums: alloc(sums)?,
                        scales: alloc(scales)?,
                        rows,
                        columns,
                    })
                }
                None => None,
            },
        };
        // the slots' region, the first slot mapped ([`Self::draw_contexts_on`] maps the others where no budget draws them)
        let (positions_at, items_at, span) = slot_parts(shape, rows);
        let granule = card.growable_granule().map_err(fail)?.max(1);
        let slot_stride = span.div_ceil(granule) * granule;
        let mut slot_region = card
            .reserve_growable(slot_stride * DEFERRED_PROMPT_PASSES, slot_stride)
            .map_err(fail)?;
        slot_region.map(0, slot_stride).map_err(fail)?;
        let region = slot_region.buffer();
        let mut slots = Vec::with_capacity(DEFERRED_PROMPT_PASSES);
        for slot in 0..DEFERRED_PROMPT_PASSES {
            let at = slot * slot_stride;
            slots.push(PromptSlot {
                capture: region
                    .alias(at, slot_capture_bytes(shape, rows))
                    .map_err(fail)?,
                positions: region.alias(at + positions_at, rows * 4).map_err(fail)?,
                items: region.alias(at + items_at, ITEMS_BYTES).map_err(fail)?,
            });
        }
        let cos = AngleTable::mapped(card, &words(&cos))?;
        let sin = AngleTable::mapped(card, &words(&sin))?;
        let mut contexts = DraftContexts::new(seats, window, kv).map_err(fail)?;
        // the sliding layers keep their window in rings, whose rows follow the seats' in the table
        contexts.ring_windows(rings);
        // (a draft pass is told where each seat's window begins, [`seat_records`])
        contexts.reads_from_base(1);
        let mirror = contexts.table_bytes();
        let table = held::drafter_upload(card, &mirror)?;
        let (bytes, small) = count.close();
        Ok(Self {
            shape: shape.clone(),
            non_causal,
            layout,
            image: image_buffer,
            kernels,
            never_proposed,
            cos,
            sin,
            table_positions,
            keys,
            values,
            windowed,
            arenas,
            extent_bytes,
            whole_pool: Vec::new(),
            told_short: false,
            table,
            mirror,
            contexts,
            capture_rows: rows,
            work,
            slots,
            capture_to: CaptureTo::Narrow,
            slot_region,
            slot_stride,
            held: None,
            waiting: std::collections::VecDeque::new(),
            drawn: DrawnDrafts::default(),
            defer: false,
            packing: None,
            verifying: HashMap::new(),
            asked_once: std::collections::HashSet::new(),
            let_go: std::collections::HashSet::new(),
            _small: small,
            _accounts: held::class_accounts(
                card,
                weights,
                bytes.saturating_sub(weights) + slot_stride as u64,
            ),
        })
    }

    /// **The context pool draws on `account` from now on** (the target card's one byte budget: AMD's `draw_contexts_on`, the
    /// coordinator's design of 2026-12-08): nothing is mapped now, every extent is mapped as a promised seat's context or
    /// ring takes it, and the extent of the block past the pool with the pool's last ([`Self::map_pool_extent`]; a ring row
    /// names no block past its ring), so a budget never refuses the drafter at its attach. Beside a target with no budget
    /// the pool and the block past it ([`DraftContexts::arena_extents`]) and every ring are mapped now and counted with the
    /// drafter's buffers. What was mapped before goes back first (a drafter attached before its target joined the ledger);
    /// a context held refuses before anything changes.
    ///
    /// # Errors
    /// A context held (nothing changed), or with no budget an extent the card refuses (nothing of the pool left mapped).
    pub(crate) fn draw_contexts_on(
        &mut self,
        card: &Arc<Card>,
        account: Option<&Arc<tenta_cache::device_ledger::Account>>,
    ) -> R<()> {
        if !self.waiting.is_empty() || self.held.is_some() {
            return Err(refused(
                "a drafter whose appends wait draws its contexts on another budget",
            ));
        }
        prepare_context_backing(&mut self.contexts, account.is_some())?;
        // The idle check above precedes any resize. For a table with no
        // physical layers, only the host's free list and references grow.
        // Its device rows already cover the served window. The full group
        // has zero slots below and every ring keeps its original backing.
        if account.is_none() && self.table_is_logical() {
            self.contexts.size_by_need().map_err(fail)?;
        }
        // the slots past the first are mapped again below, or by the passes that take them
        let past_the_first = self.slot_stride * (DEFERRED_PROMPT_PASSES - 1);
        self.slot_region
            .unmap(self.slot_stride, past_the_first)
            .map_err(fail)?;
        self.packing = None;
        self.unmap_extents(0..self.slots(false), false);
        self.unmap_extents(0..self.slots(true), true);
        self.whole_pool.clear();
        let Some(account) = account else {
            let whole = self
                .contexts
                .arena_extents(CONTEXT_EXTENT_BLOCKS)
                .min(self.slots(false));
            for (ring, extents) in [(false, whole), (true, self.slots(true))] {
                for extent in 0..extents {
                    if let Err(error) = self.map_extent(extent, ring) {
                        self.unmap_extents(0..self.slots(false), false);
                        self.unmap_extents(0..self.slots(true), true);
                        return Err(error);
                    }
                }
            }
            let rings: Vec<usize> = (0..self.slots(true)).collect();
            if let Err(error) = self.slot_region.map(self.slot_stride, past_the_first) {
                self.unmap_extents(0..self.slots(false), false);
                self.unmap_extents(0..self.slots(true), true);
                return Err(fail(error));
            }
            self.contexts.ring_backed(&rings);
            let mapped: usize = self.arenas.iter().map(GrowableBuffer::mapped_bytes).sum();
            self.whole_pool = held::class_accounts(card, 0, (mapped + past_the_first) as u64);
            return Ok(());
        };
        // (nothing is mapped, so no attach is refused; the first slot stays the drafter's own count)
        for arena in &mut self.arenas {
            arena.attach_account(Arc::clone(account)).map_err(fail)?;
        }
        self.slot_region.charge_later_maps(Arc::clone(account));
        Ok(())
    }

    /// **The extents mapped with pool extent `extent`**: itself, and with the pool's last the extent past it where the block
    /// past the pool begins one of its own.
    fn extent_span(&self, extent: usize) -> std::ops::Range<usize> {
        if extent + 1 == self.contexts.pool_extents() {
            extent..self.contexts.arena_extents(CONTEXT_EXTENT_BLOCKS)
        } else {
            extent..extent + 1
        }
    }

    /// The last pool extent also backs the block immediately past the pool.
    /// Include its physical extent on both the promise and the return path.
    fn pool_span_bytes(&self, first: usize, end: usize) -> u64 {
        if first >= end {
            return 0;
        }
        (self.extent_span(end - 1).end - first) as u64 * self.extent_charge(false)
    }

    /// Maps pool extent `extent` and what goes with it ([`Self::extent_span`]); none where one refuses.
    fn map_pool_extent(&mut self, extent: usize) -> R<()> {
        let span = self.extent_span(extent);
        for at in span.clone() {
            if let Err(error) = self.map_extent(at, false) {
                self.unmap_extents(span.start..at, false);
                return Err(error);
            }
        }
        Ok(())
    }

    /// **The first table entry a seat's sliding layers are read and written through**: its ring row's where the sliding
    /// layers keep rings (a seat that holds a context holds a ring there, `DraftContexts::plan_append`), else `entry_at`,
    /// its own row's.
    fn ring_entry(&self, seat: usize, entry_at: usize) -> R<usize> {
        if !self.contexts.rings() {
            return Ok(entry_at);
        }
        self.contexts
            .window_row(seat)
            .map(|window| window.at() / 4)
            .ok_or_else(|| refused("a drafter seat that holds no ring"))
    }

    /// Whether layer `layer`'s keys and values are rings.
    fn ringed(&self, layer: usize) -> bool {
        self.contexts.rings() && self.windowed.get(layer).copied().unwrap_or(false)
    }

    /// With every key and value in a ring the ordinary table is only a
    /// position index. Use the same layer partition as `group`: a missing
    /// flag, an empty set or a full layer must keep the physical pool limit.
    fn table_is_logical(&self) -> bool {
        let layers = self.shape.layers;
        layers > 0
            && self.keys.len() == layers
            && self.values.len() == layers
            && self.arenas.len() == 2 * layers
            && self.windowed.len() == layers
            && self.contexts.ring_pool_extents() > 0
            && (0..layers).all(|layer| self.ringed(layer))
    }

    /// **The arenas of one group** (`ring`: the sliding layers' rings, else the table's layers), by index: each layer's
    /// keys and its values.
    fn group(&self, ring: bool) -> Vec<usize> {
        let layers = self.keys.len();
        (0..layers)
            .filter(|&layer| self.ringed(layer) == ring)
            .flat_map(|layer| [layer, layers + layer])
            .collect()
    }

    /// The extents the arenas of one group are reserved in.
    fn slots(&self, ring: bool) -> usize {
        self.group(ring).first().map_or(0, |&index| {
            self.arenas[index].reserved() / self.extent_bytes
        })
    }

    /// Maps extent `extent` of every arena of one group, zeroed (a masked row's value must be finite); none where one
    /// refuses.
    fn map_extent(&mut self, extent: usize, ring: bool) -> R<()> {
        let at = extent * self.extent_bytes;
        for index in self.group(ring) {
            if let Err(error) = self.arenas[index].map(at, self.extent_bytes) {
                self.unmap_extents(extent..extent + 1, ring);
                return Err(fail(error));
            }
        }
        Ok(())
    }

    /// Unmaps `extents` of every arena of one group (an extent with no memory is passed over).
    fn unmap_extents(&mut self, extents: std::ops::Range<usize>, ring: bool) {
        let (at, len) = (
            extents.start * self.extent_bytes,
            extents.len() * self.extent_bytes,
        );
        for index in self.group(ring) {
            let _ = self.arenas[index].unmap(at, len);
        }
    }

    /// **Maps one group's extents `from..to`** (a pool extent with what goes with it), as far as the budget maps them: the
    /// extents backed after. A refusal is told on stderr once a shortage where `tell`.
    fn back_extents(&mut self, (from, to): (usize, usize), ring: bool, tell: bool) -> usize {
        let mut backed = from;
        for extent in from..to {
            let mapped = if ring {
                self.map_extent(extent, true)
            } else {
                self.map_pool_extent(extent)
            };
            match mapped {
                Ok(()) => {
                    backed = extent + 1;
                    self.told_short = false;
                }
                Err(error) => {
                    if tell && !self.told_short {
                        eprintln!(
                            "tenta-backend-nvidia layered_drafter_extent_short ring={ring} backed={from} wanted={} {}",
                            to - from,
                            error.0
                        );
                        self.told_short = true;
                    }
                    break;
                }
            }
        }
        backed
    }

    /// **Backs the extents `wanted` more blocks and `rings` more ring blocks take past the free ones** (the shared
    /// `DraftContexts::extents_for` and `DraftContexts::ring_extents_for`), as far as the budget maps them: a refused
    /// extent leaves the pool where it stood, and a context that finds no block drafts nothing (the target's blocks come
    /// first).
    fn back_blocks(&mut self, wanted: usize, rings: usize) {
        let extents = self.contexts.extents_for(wanted);
        if extents > 0 {
            let from = self.contexts.backed_extents();
            let backed = self.back_extents((from, from + extents), false, true);
            let _ = self.contexts.grow_to(backed);
        }
        let extents = self.contexts.ring_extents_for(rings);
        if let (Some(&from), Some(&last)) = (extents.first(), extents.last()) {
            let backed = self.back_extents((from, last + 1), true, true);
            self.contexts.ring_backed(&extents[..backed - from]);
        }
    }

    /// **Backs the extents the promised seats' contexts and rings take** (`promised`, each seat's promised positions; the
    /// shared `DraftContexts::promised_extents` and `DraftContexts::ring_promised_extents`), at the promise and not in a
    /// pass. `false` where an extent the budget refused stopped it (the extents mapped before it stay).
    pub(crate) fn back_promised(&mut self, promised: &[usize]) -> bool {
        let wanted = self.contexts.promised_extents(promised.iter().copied());
        let from = self.contexts.backed_extents();
        let backed = self.back_extents((from, wanted.max(from)), false, false);
        let _ = self.contexts.grow_to(backed);
        let mut whole = backed >= wanted;
        let wanted = self
            .contexts
            .ring_promised_extents(promised.iter().copied());
        let extents = self.contexts.ring_extents_to(wanted);
        if let (Some(&from), Some(&last)) = (extents.first(), extents.last()) {
            let backed = self.back_extents((from, last + 1), true, false);
            self.contexts.ring_backed(&extents[..backed - from]);
            whole &= backed > last;
        }
        whole
    }

    /// **Gives back the backed extents no block or ring holds**, from the top of each group, each unmapped before the group
    /// shrinks past it: an extent whose unmap the card refused stays backed, and the extents given are the ones unmapped.
    /// An extent left part mapped (one arena refused after another gave) is out of reach too, and its next map maps what it
    /// lacks.
    pub(crate) fn give_back_spare_extents(&mut self) -> usize {
        // the prompt slots nothing reads first (their bytes count among the spare ones, [`Self::spare_context_bytes`])
        for slot in self.spare_slots(false) {
            if self
                .slot_region
                .unmap(slot * self.slot_stride, self.slot_stride)
                .is_err()
            {
                break;
            }
            if self.packing.is_some_and(|(packing, ..)| packing == slot) {
                self.packing = None;
            }
        }
        let mut given = 0;
        for ring in [false, true] {
            // (each group's spare extents from the top: the rings' as the shared plan orders them)
            let spare: Vec<usize> = if ring {
                self.contexts.ring_spare_extents(0)
            } else {
                let (spare, backed) = (
                    self.contexts.spare_extents(0),
                    self.contexts.backed_extents(),
                );
                (backed - spare..backed).rev().collect()
            };
            if spare.is_empty() {
                continue;
            }
            let mut out = Vec::with_capacity(spare.len());
            let mut gone = 0;
            for &extent in &spare {
                let span = if ring {
                    extent..extent + 1
                } else {
                    self.extent_span(extent)
                };
                let (at, len) = (
                    span.start * self.extent_bytes,
                    span.len() * self.extent_bytes,
                );
                let mut refused = None;
                for (place, index) in self.group(ring).into_iter().enumerate() {
                    if self.arenas[index].unmap(at, len).is_err() {
                        refused = Some(place);
                        break;
                    }
                }
                match refused {
                    None => {
                        out.push(extent);
                        gone += 1;
                    }
                    Some(0) => break,
                    Some(_) => {
                        out.push(extent);
                        break;
                    }
                }
            }
            let shrunk = if ring {
                self.contexts.ring_given_back(&out)
            } else {
                let kept = out
                    .last()
                    .map_or(self.contexts.backed_extents(), |&extent| extent);
                self.contexts.shrink_to(kept)
            };
            if shrunk.is_ok() {
                given += gone;
            }
        }
        given
    }

    /// The bytes of `P` one extent of every arena of one group takes (in the card's granules).
    fn extent_charge(&self, ring: bool) -> u64 {
        let group = self.group(ring);
        group.len() as u64
            * group
                .first()
                .map_or(0, |&index| self.arenas[index].extent_bytes() as u64)
    }

    /// **The bytes of `P` the promised seats' contexts and rings still want mapped** (`promised`, each seat's promised
    /// positions): the extents they need past those backed in each group, the block past the pool's with the pool's last
    /// ([`Self::extent_span`]). Zero for a pool mapped whole.
    pub(crate) fn record_bytes_wanted(&self, promised: &[usize]) -> u64 {
        let wanted = self.contexts.promised_extents(promised.iter().copied());
        let pool = self.pool_span_bytes(self.contexts.backed_extents(), wanted);
        let rings = self
            .contexts
            .ring_promised_extents(promised.iter().copied())
            .saturating_sub(self.contexts.ring_backed_extents());
        pool + rings as u64 * self.extent_charge(true)
    }

    /// **The bytes of `P` a room road's give takes back**: the backed extents no block or ring holds, and the prompt slots
    /// past the first no cut pass holds, a slot that waiting appends read among them (the give queues them first: a
    /// request's last appends wait past its end, and the slots they pin are the room a next request is promised from).
    pub(crate) fn spare_context_bytes(&self) -> u64 {
        let end = self.contexts.backed_extents();
        self.pool_span_bytes(end - self.contexts.spare_extents(0), end)
            + self.contexts.ring_spare_extents(0).len() as u64 * self.extent_charge(true)
            + (self.spare_slots(true).len() * self.slot_stride) as u64
    }

    /// **`seat`'s request drafts nothing (`out`), or its next may again** (`DraftContexts::leave_out`, `take_in`): a seat
    /// left out is released as [`Self::release`] releases it, its waiting appends dropped.
    pub(crate) fn leave_out(&mut self, seat: usize, out: bool) -> bool {
        if out {
            self.verifying.remove(&seat);
            self.asked_once.remove(&seat);
            self.drop_waiting(seat);
            self.contexts.leave_out(seat)
        } else {
            self.contexts.take_in(seat)
        }
    }

    /// The drafter's shape.
    pub(crate) const fn shape(&self) -> &DFlashShape {
        &self.shape
    }

    /// The shared bookkeeping.
    pub(crate) const fn contexts(&self) -> &DraftContexts {
        &self.contexts
    }

    /// The shared bookkeeping, to change.
    pub(crate) const fn contexts_mut(&mut self) -> &mut DraftContexts {
        &mut self.contexts
    }

    /// **Seat `seat`'s verify run began at `first`** (its commit keeps its context to what the commit kept).
    pub(crate) fn note_verify(&mut self, seat: usize, first: usize) {
        self.verifying.insert(seat, first);
    }

    /// **A verify's commit**: `seat` keeps `kept` rows of its run.
    pub(crate) fn commit(&mut self, seat: usize, kept: usize) {
        if let Some(first) = self.verifying.remove(&seat) {
            self.contexts.keep(seat, first + kept);
        }
    }

    /// **A verify cancelled**: the seat's context stands where its run began.
    pub(crate) fn cancel(&mut self, seat: usize) {
        if let Some(first) = self.verifying.remove(&seat) {
            self.contexts.keep(seat, first);
        }
    }

    /// **A chained step of `rows` rows lets go the contexts of its seats the host holds plain** (the shared
    /// `draft_contexts::chained_step_lets_go`): on a model whose seats cannot rewind (`rewinds` false) and beside no prompt
    /// cut at a layer (`beside_cut`), a seat of a step of several rows, or one that asked no draft since its context began,
    /// is let go at once, not after the shared idle passes: its append is never queued and its ring goes back.
    pub(crate) fn chained_step_lets_go(
        &mut self,
        seats: &[usize],
        rows: usize,
        rewinds: bool,
        beside_cut: bool,
    ) {
        for &seat in seats {
            if self.contexts.held(seat).is_some()
                && !self.contexts.is_kept_fed(seat)
                && tenta_pool_runtime::draft_contexts::chained_step_lets_go(
                    self.asked_once.contains(&seat),
                    rows,
                    rewinds,
                    beside_cut,
                )
            {
                self.release(seat);
            }
        }
    }

    /// **The host's gate let `seat`'s request go for good** (ABI 86's `let_go_drafting`, the shared
    /// [`DraftContexts::let_go_for_good`], as AMD's `LayeredDrafter::let_go_for_good`): its feed note stands idle, so no
    /// pass appends its rows and no chained step of it is held back for a draft, and its context goes now with its waiting
    /// appends, where it waited out the shared idle passes; a seat a copy in flight pins goes at the next pass that carries
    /// it ([`DraftContexts::note_pass`], whose seats' waiting appends [`Self::follow`] drops).
    ///
    /// The seat is marked let go until its next request ([`Self::take_in_let_go`]): no draft of it is asked or made, beside
    /// another seat's ask or ahead of its own, and its next draft named by its last verify is forgotten.
    pub(crate) fn let_go_for_good(&mut self, seat: usize) {
        self.let_go.insert(seat);
        self.verifying.remove(&seat);
        self.asked_once.remove(&seat);
        self.contexts.expect(seat, None);
        if self.contexts.let_go_for_good(seat) {
            self.drop_waiting(seat);
        }
    }

    /// **`seat`'s next request starts** (its first promise): a seat the host's gate let go may be drafted again. Its
    /// context, gone with the let-go or at the pass after it, starts again from position zero or at an attached prefix,
    /// either of which drops whatever the shared bookkeeping kept of the last request.
    pub(crate) fn take_in_let_go(&mut self, seat: usize) {
        self.let_go.remove(&seat);
    }

    /// **A seat let go**: its context and its pending run gone, and its waiting appends with it ([`Self::drop_waiting`]).
    pub(crate) fn release(&mut self, seat: usize) {
        self.verifying.remove(&seat);
        self.asked_once.remove(&seat);
        self.contexts.release(seat);
        self.drop_waiting(seat);
    }

    /// **`seat`'s waiting appends are of a context it no longer holds** (let go, or started again from position zero): a
    /// waiting append that writes no other seat is dropped, its launches never queued (its blocks went back with the seat's
    /// context; an append queued later is queued behind every one still waiting). A warm seat's next prompt so never runs
    /// the last prompt's appends, nor waits for them when the slots are full.
    ///
    /// An append that writes other seats too stays, `seat` among its dropped seats: its items of `seat`'s segments write
    /// no row when it is queued ([`Self::queue_oldest`]).
    fn drop_waiting(&mut self, seat: usize) {
        for append in &mut self.waiting {
            if append.seats.contains(&seat) {
                append.seats.retain(|held| *held != seat);
                append.dropped.push(seat);
            }
        }
        self.waiting.retain(|append| !append.seats.is_empty());
    }

    /// **A seat that drafts nothing until it starts again** ([`DraftContexts::forget`]), and its waiting appends dropped.
    fn forget(&mut self, seat: usize) {
        self.contexts.forget(seat);
        self.drop_waiting(seat);
    }

    /// **A seat cut back to `positions`**: its context ends there too, as behind a verify's commit
    /// ([`DraftContexts::keep`]); the row of a step thrown away is written over by the seat's next one. A context that
    /// begins past the cut is let go, as the seat's next run would let it go.
    pub(crate) fn cut_to(&mut self, seat: usize, positions: usize) {
        if self
            .contexts
            .held(seat)
            .is_none_or(|held| held <= positions)
        {
            return;
        }
        if self.contexts.base(seat) <= positions {
            self.contexts.keep(seat, positions);
        } else {
            self.forget(seat);
        }
    }

    /// **A seat attached to a prefix the drafter never saw** ([`DraftContexts::start_at`]): its context starts at
    /// `position`, and its waiting appends, of a context it no longer holds, are dropped.
    pub(crate) fn start_at(&mut self, seat: usize, position: usize) {
        self.asked_once.remove(&seat);
        self.drop_waiting(seat);
        self.contexts.start_at(seat, position);
    }

    /// **An append's items with the dropped seats' segments writing no row** (`rows`, the item's fourth word, zero on the
    /// card), set on `stream` before the append is queued: no host write, which would wait for a chained round on the
    /// stream that waits on the host (ABI 79's turn).
    fn drop_items(&self, append: &WaitingAppend, stream: &Stream) -> R<()> {
        let (items, at) = &append.items;
        let base = at / 32;
        for (layer, &(first, count)) in append.spans.iter().enumerate() {
            let seats = if self.ringed(layer) {
                &append.segment_seats.1
            } else {
                &append.segment_seats.0
            };
            for kind in 0..2 {
                for (index, seat) in seats.iter().enumerate().take(count) {
                    if append.dropped.contains(seat) {
                        // the record's row count zeroed on the stream (no host write: a chained round may wait on it)
                        let record = (first + kind * count + index - base) * 32;
                        if record + 16 <= items.len() {
                            view(&self.slots[append.slot].items, at + record + 12, 4)?
                                .fill_async(0, stream)
                                .map_err(fail)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn matrix(&self, kind: DFlashMatrix, index: usize) -> R<(DeviceView<'_>, u32, u32)> {
        let placed = self.layout.placed_matrix(kind, index).map_err(fail)?;
        let view = self
            .image
            .view(placed.offset, placed.bytes())
            .map_err(fail)?;
        Ok((view, placed.rows as u32, placed.columns as u32))
    }

    fn vector(&self, kind: DFlashVector, index: usize) -> R<DeviceView<'_>> {
        let placed = self.layout.placed_vector(kind, index).map_err(fail)?;
        self.image
            .view(placed.offset, placed.elements * 4)
            .map_err(fail)
    }

    /// Whether matrix `kind`/`index` is a `Q4_K` plane read by the per-token INT8 tile.
    fn token_matrix(&self, kind: DFlashMatrix, index: usize) -> R<bool> {
        Ok(self
            .layout
            .placed_matrix(kind, index)
            .map_err(fail)?
            .encoding
            == DFlashEncoding::Q4K)
    }

    /// **Whether the target's taps are captured as per-token codes** (a `Q4_K` drafter's context parts read them).
    fn token_taps(&self) -> R<bool> {
        self.token_matrix(DFlashMatrix::Context, 0)
    }

    /// The resident product of matrix `kind`/`index` over `rows` rows of `input` (`f32`), into `out`: a `Q8_0` matrix's on
    /// the matrix unit over the rows rounded to half at every row count ([`NARROW_CAPTURE_ROWS`]), a `Q4_K` plane's on the
    /// per-token INT8 tile ([`Self::token_products`]).
    fn product(
        &self,
        stream: &Stream,
        (kind, index): (DFlashMatrix, usize),
        input: Arg<'_>,
        out: Arg<'_>,
        rows: u32,
    ) -> R<()> {
        if self.token_matrix(kind, index)? {
            return self.token_products(stream, input, &[((kind, index), out)], rows);
        }
        let (_, _, k) = self.matrix(kind, index)?;
        self.to_half(stream, input, Arg::Ptr(&self.work.half), rows * k)?;
        self.half_product(stream, (kind, index), Arg::Ptr(&self.work.half), out, rows)
    }

    /// **The products of `matrices` over the same `rows` rows of `input`** (`f32`), each into its output: a `Q8_0`
    /// matrix's input is rounded to half once for all of them, the values each [`Self::product`] rounds, so the same bits.
    /// Matrices of different input widths cannot share an input on either road: refused before anything is queued.
    fn products(
        &self,
        stream: &Stream,
        input: Arg<'_>,
        matrices: &[((DFlashMatrix, usize), Arg<'_>)],
        rows: u32,
    ) -> R<()> {
        let Some(&((kind, index), _)) = matrices.first() else {
            return Ok(());
        };
        let (_, _, k) = self.matrix(kind, index)?;
        let tokens = self.token_matrix(kind, index)?;
        for &((kind, index), _) in matrices {
            if self.matrix(kind, index)?.2 != k || self.token_matrix(kind, index)? != tokens {
                return Err(refused(
                    "products of one input over matrices of different widths or encodings",
                ));
            }
        }
        if tokens {
            return self.token_products(stream, input, matrices, rows);
        }
        self.to_half(stream, input, Arg::Ptr(&self.work.half), rows * k)?;
        for &(matrix, out) in matrices {
            self.half_product(stream, matrix, Arg::Ptr(&self.work.half), out, rows)?;
        }
        Ok(())
    }

    /// **The products of `matrices`** (`Q4_K` planes, the token tile's one-run planes) **over the same `rows` rows of
    /// `input`** (`f32`): the rows quantised once to per-token INT8 (`q4k_token_quantize`, one scale a row: the shared
    /// definition `tenta_quant::token_int8`), then each plane's product on the integer tile at the rows' tiling
    /// (`product_tiling`; every tiling answers the same bits), each into its output. A row's codes and its outputs are its
    /// own, alone and in any pass.
    fn token_products(
        &self,
        stream: &Stream,
        input: Arg<'_>,
        matrices: &[((DFlashMatrix, usize), Arg<'_>)],
        rows: u32,
    ) -> R<()> {
        let Some(&((kind, index), _)) = matrices.first() else {
            return Ok(());
        };
        let (_, _, k) = self.matrix(kind, index)?;
        let [codes, sums, scales] = self.quantize(stream, input, k, rows)?;
        let codes = [Arg::Ptr(codes), Arg::Ptr(sums), Arg::Ptr(scales)];
        for &(matrix, out) in matrices {
            self.token_tile(stream, matrix, codes, out, rows)?;
        }
        Ok(())
    }

    /// **`rows` rows of `input`** (`f32`, `k` columns) **quantised to per-token INT8** into the drafter's codes: what a
    /// `Q4_K` product reads, and what a head on the token tile reads of the proposal rows.
    ///
    /// # Errors
    /// A drafter that keeps no codes, rows past them, or a driver refusal.
    pub(crate) fn quantize(
        &self,
        stream: &Stream,
        input: Arg<'_>,
        k: u32,
        rows: u32,
    ) -> R<[&DeviceBuffer; 3]> {
        let token = self
            .work
            .token
            .as_ref()
            .ok_or_else(|| refused("a drafter that keeps no per-token codes"))?;
        if rows as usize > token.rows || k as usize > token.columns {
            return Err(refused(format!(
                "{rows} rows of {k} past the drafter's per-token codes ({} of {})",
                token.rows, token.columns
            )));
        }
        self.quantize_into(
            stream,
            input,
            [
                Arg::Ptr(&token.codes),
                Arg::Ptr(&token.sums),
                Arg::Ptr(&token.scales),
            ],
            k,
            rows,
        )?;
        Ok([&token.codes, &token.sums, &token.scales])
    }

    /// The quantiser of `rows` rows of `input` (`k` columns) into `codes` (codes, run sums, scales).
    fn quantize_into(
        &self,
        stream: &Stream,
        input: Arg<'_>,
        [codes, sums, scales]: [Arg<'_>; 3],
        k: u32,
        rows: u32,
    ) -> R<()> {
        let token = self
            .kernels
            .token
            .as_ref()
            .ok_or_else(|| refused("a drafter with no per-token road"))?;
        let c = quantize_launch_config(k, rows)
            .map_err(|refusal| refused(format!("the drafter's quantiser: {refusal:?}")))?;
        token.quantize.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[input, codes, sums, scales, Arg::U32(k), Arg::U32(rows)],
            Some(stream),
        )?;
        Ok(())
    }

    /// **The product of `Q4_K` plane `kind`/`index` over `rows` rows of per-token `codes`** (codes, run sums, scales) on
    /// the integer tile, into `out` (`f32`).
    fn token_tile(
        &self,
        stream: &Stream,
        (kind, index): (DFlashMatrix, usize),
        [codes, sums, scales]: [Arg<'_>; 3],
        out: Arg<'_>,
        rows: u32,
    ) -> R<()> {
        let (plane, n, k) = self.matrix(kind, index)?;
        let token = self
            .kernels
            .token
            .as_ref()
            .ok_or_else(|| refused("a drafter with no per-token road"))?;
        let tiling = product_tiling(token.target, rows);
        let (_, kernel) = token
            .tiles
            .iter()
            .find(|(of, _)| *of == tiling)
            .ok_or_else(|| refused(format!("no token tile of tiling {tiling:?}")))?;
        let (row_tiles, groups) = tiling;
        let c = tile_launch_config(k, n, rows, row_tiles, groups, TileInput::Codes).map_err(
            |refusal| {
                refused(format!(
                    "the drafter's {kind:?} {index} product: {refusal:?}"
                ))
            },
        )?;
        kernel.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::View(&plane),
                codes,
                sums,
                scales,
                out,
                Arg::U32(k),
                Arg::U32(n),
                Arg::U32(rows),
            ],
            Some(stream),
        )?;
        Ok(())
    }

    /// **Tap `index`'s per-token codes in prompt slot `slot`** (a `Q4_K` drafter's capture, [`Self::token_taps`]): within
    /// the tap's place (`capture rows x model_dim` halves' bytes, which hold them), its codes `[rows][model_dim]` from the
    /// place's first byte, its run sums from `capture rows x model_dim`, its scales behind them, each for `rows` rows.
    fn slot_codes(&self, slot: usize, index: usize, rows: usize) -> R<[DeviceView<'_>; 3]> {
        let (d, held) = (self.shape.model_dim, self.capture_rows);
        let place = index * held * d * 2;
        let sums = place + held * d;
        let scales = sums + held * (d / 256) * 4;
        let capture = &self.slots[slot].capture;
        Ok([
            view(capture, place, rows * d)?,
            view(capture, sums, rows * (d / 256) * 4)?,
            view(capture, scales, rows * 4)?,
        ])
    }

    /// `count` values of `input`, `f32`, into `out` in half precision (round to nearest even).
    fn to_half(&self, stream: &Stream, input: Arg<'_>, out: Arg<'_>, count: u32) -> R<()> {
        self.kernels.products.to_half(stream, input, out, count)
    }

    /// The product of matrix `kind`/`index` on the matrix unit over `rows` half rows of `input`, into `out` (`f32`), read
    /// from the image's steps.
    fn half_product(
        &self,
        stream: &Stream,
        (kind, index): (DFlashMatrix, usize),
        input: Arg<'_>,
        out: Arg<'_>,
        rows: u32,
    ) -> R<()> {
        let (matrix, n, k) = self.matrix(kind, index)?;
        self.kernels
            .products
            .half_product(stream, (&matrix, n, k), input, out, rows)
    }

    /// `out = rms(input) * gain`, `rows` rows of `width`.
    fn rms(
        &self,
        stream: &Stream,
        (input, out): (&DeviceBuffer, &DeviceBuffer),
        gain: &DeviceView<'_>,
        width: usize,
        rows: u32,
    ) -> R<()> {
        self.kernels.rms.launch(
            [rows, 1, 1],
            [rms_norm::RMS_THREADS as u32, 1, 1],
            0,
            &[
                Arg::Ptr(input),
                Arg::View(gain),
                Arg::Ptr(out),
                Arg::U32(width as u32),
                f(self.shape.epsilon),
            ],
            Some(stream),
        )?;
        Ok(())
    }

    /// `a += b` over `n` values.
    fn add(&self, stream: &Stream, a: &DeviceBuffer, b: &DeviceBuffer, n: u32) -> R<()> {
        self.kernels.add.launch(
            [n.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &[Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(a), Arg::U32(n)],
            Some(stream),
        )?;
        Ok(())
    }

    /// The rotary of `heads` heads of `rows` rows of `buffer` at the positions of `positions`.
    fn rotate(
        &self,
        stream: &Stream,
        (buffer, positions): (&DeviceBuffer, &DeviceView<'_>),
        heads: u32,
        rows: u32,
    ) -> R<()> {
        let half = self.shape.head_dim as u32 / 2;
        let r = rotary::launch_config(rows, heads, half).ok_or("the drafter's rotary launch")?;
        self.kernels.rotary.launch(
            r.grid,
            r.block,
            0,
            &[
                Arg::Ptr(buffer),
                Arg::U64(self.cos.address),
                Arg::U64(self.sin.address),
                Arg::View(positions),
                Arg::U32(heads),
                Arg::U32(self.shape.head_dim as u32),
                Arg::U32(half),
                Arg::U32(rows),
            ],
            Some(stream),
        )?;
        Ok(())
    }

    /// **The capture of target layer `ordinal`'s output**, queued in the pass behind it: the pass's `rows` rows of the
    /// residual `x`, copied to the layer's tap where [`Self::before_pass`] put the pass ([`CaptureTo`]): `f32` into the
    /// narrow capture, or in half precision into a prompt slot (the bits the half product of the append reads either way).
    /// Nothing where no drafter reads the layer or the pass is wider than a capture.
    pub(crate) fn capture(
        &self,
        ordinal: usize,
        x: &DeviceBuffer,
        rows: u32,
        stream: &Stream,
    ) -> R<()> {
        let Some(index) = draft_contexts::tap_index(&self.shape, ordinal) else {
            return Ok(());
        };
        if rows as usize > self.capture_rows {
            return Ok(());
        }
        let d = self.shape.model_dim;
        let words = rows * d as u32;
        let narrow = narrow_rows(self.capture_rows);
        let (slot, waits) = match self.capture_to {
            CaptureTo::Nothing => return Ok(()),
            CaptureTo::Slot { slot, waits } => (slot, waits),
            CaptureTo::Narrow if rows as usize <= narrow => {
                let to = self
                    .work
                    .capture
                    .view(index * narrow * d * 4, words as usize * 4)
                    .map_err(fail)?;
                return self.copy(stream, x, &to, words);
            }
            CaptureTo::Narrow => {
                return Err(refused(
                    "a drafter capture wider than the narrow capture outside a slot",
                ));
            }
            CaptureTo::Packed { .. } => {
                return Err(refused("a drafter pass that captures into a packed slot"));
            }
        };
        let to = self.slots[slot]
            .capture
            .view(index * self.capture_rows * d * 2, words as usize * 2)
            .map_err(fail)?;
        // the trace reads the taps back on the host: only a prompt slot's pass, never a decode that may be a graph's
        // capture (the review's Medium of 2026-12-13)
        if waits && crate::diagnostics::drafter_trace_on() {
            trace_taps(stream, x, ordinal, rows, words)?;
        }
        // a `Q4_K` drafter's slot holds the taps as the per-token codes its context parts read, in the tap's place
        if self.token_taps()? {
            let [codes, sums, scales] = self.slot_codes(slot, index, rows as usize)?;
            return self.quantize_into(
                stream,
                Arg::Ptr(x),
                [Arg::View(&codes), Arg::View(&sums), Arg::View(&scales)],
                d as u32,
                rows,
            );
        }
        self.to_half(stream, Arg::Ptr(x), Arg::View(&to), words)
    }

    /// `words` values of `x` into `to`.
    fn copy(&self, stream: &Stream, x: &DeviceBuffer, to: &DeviceView<'_>, words: u32) -> R<()> {
        self.kernels.copy.launch(
            [words.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &[Arg::Ptr(x), Arg::View(to), Arg::U32(words)],
            Some(stream),
        )?;
        Ok(())
    }

    /// **The append items of each layer's segments** (`(row of the source, rows, table row's first entry, first position)`,
    /// each inside one block of its seat): `full` for a full layer, `ring` for a sliding one whose keys and values are
    /// rings. One item a segment, every layer's keys then values: its arena, its source row, its rows and its physical
    /// position through the row (`at`, the row's first entry). Answers the items and each layer's first key item and
    /// count (its value items follow its key items).
    fn items(
        &self,
        full: &[(usize, usize, usize, usize)],
        ring: &[(usize, usize, usize, usize)],
    ) -> R<(Vec<u8>, Vec<LayerItems>)> {
        let mut table = Vec::with_capacity(self.shape.layers * 2 * full.len().max(ring.len()) * 32);
        let mut spans = Vec::with_capacity(self.shape.layers);
        let mut first = 0;
        for layer in 0..self.shape.layers {
            let segments = if self.ringed(layer) { ring } else { full };
            spans.push((first, segments.len()));
            first += 2 * segments.len();
            for arena in [&self.keys[layer], &self.values[layer]] {
                let address = arena.address();
                for &(row, rows, entry_at, position) in segments {
                    let at = entry_at + position / DRAFT_BLOCK;
                    let entry = self
                        .mirror
                        .get(4 * at..4 * at + 4)
                        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                        .ok_or_else(|| refused("a drafter segment past its table row"))?;
                    let physical = entry as usize * DRAFT_BLOCK + position % DRAFT_BLOCK;
                    for word in [
                        address as u32,
                        (address >> 32) as u32,
                        row as u32,
                        rows as u32,
                        physical as u32,
                        0,
                        0,
                        0,
                    ] {
                        table.extend_from_slice(&word.to_le_bytes());
                    }
                }
            }
        }
        if table.len() > ITEMS_BYTES {
            return Err(refused(
                "a drafter append of more segments than its items hold",
            ));
        }
        Ok((table, spans))
    }

    /// The segments of runs `(row of the source, rows, table row's first entry, first position)`, cut at the pool's blocks.
    fn segments(
        runs: impl IntoIterator<Item = (usize, usize, usize, usize)>,
    ) -> Vec<(usize, usize, usize, usize)> {
        let mut segments = Vec::new();
        for (row, rows, entry_at, first) in runs {
            let mut done = 0;
            while done < rows {
                let position = first + done;
                let take = (DRAFT_BLOCK - position % DRAFT_BLOCK).min(rows - done);
                segments.push((row + done, take, entry_at, position));
                done += take;
            }
        }
        segments
    }

    /// **Where the pass of `rows` about to be queued captures** (before its launches): a prompt pass into a free prompt slot,
    /// its append to wait (the oldest waiting appends queued first where every slot is taken); a narrow pass none of whose
    /// seats asked a draft into the narrow capture, its append to wait ([`Self::append`] packs it); any other pass behind
    /// every waiting append, into the narrow capture, or into slot 0 past [`NARROW_CAPTURE_ROWS`] rows. A pass wider than a
    /// capture captures nothing.
    pub(crate) fn before_pass(&mut self, stream: &Stream, rows: &[StepRow], prompt: bool) -> R<()> {
        self.defer = false;
        if prompt {
            if rows
                .iter()
                .all(|row| self.contexts.left_out(row.slot as usize))
            {
                self.capture_to = CaptureTo::Nothing;
                return Ok(());
            }
            let slot = self.free_slot(stream)?;
            self.capture_to = CaptureTo::Slot { slot, waits: true };
            return Ok(());
        }
        let narrow = rows.len() <= narrow_rows(self.capture_rows);
        if narrow
            && !rows
                .iter()
                .any(|row| self.contexts.asked(row.slot as usize))
        {
            self.defer = true;
            self.capture_to = CaptureTo::Narrow;
            return Ok(());
        }
        self.queue_waiting(stream)?;
        self.capture_to = if !narrow {
            CaptureTo::Slot {
                slot: 0,
                waits: false,
            }
        } else {
            CaptureTo::Narrow
        };
        Ok(())
    }

    /// **Before the first segment of a prompt pass cut at a layer's end** (ABI 80; `stops` where it stops before its last
    /// layer): the pass captures into a free slot past slot 0 (a wide pass's that is not a prompt's, and a recorded decode
    /// graph's), held while the pass is cut ([`Self::held`]) so no pass between its segments captures or packs there; the
    /// append waits as a prompt pass's does once its last segment ran.
    ///
    /// # Errors
    /// No slot past the first, or a driver refusal of a waiting append queued.
    pub(crate) fn before_kept_pass(&mut self, stream: &Stream, stops: bool) -> R<()> {
        self.defer = false;
        self.held = None;
        let slot = self
            .free_slot_from(stream, 1, || {})?
            .ok_or_else(|| refused("no drafter prompt slot past the first is free"))?;
        self.capture_to = CaptureTo::Slot { slot, waits: true };
        if stops {
            self.held = Some(slot);
        }
        Ok(())
    }

    /// **Before a later segment of a cut prompt pass** (ABI 80): it captures into the slot its first segment took, given up
    /// to its append once it runs to the last layer (`stops` false).
    ///
    /// # Errors
    /// No slot held.
    pub(crate) fn resume_kept(&mut self, stops: bool) -> R<()> {
        let slot = self
            .held
            .ok_or_else(|| refused("a cut prompt pass's segment with no drafter slot held"))?;
        self.defer = false;
        self.capture_to = CaptureTo::Slot { slot, waits: true };
        if !stops {
            self.held = None;
        }
        Ok(())
    }

    /// **A cut prompt pass given up** (ABI 80): the slot it held is free; its taps are read by nothing.
    pub(crate) fn release_kept(&mut self) {
        self.held = None;
    }

    /// **Where a decode graph of `rows` rows being recorded captures** (a graph records the copies where a decode pass of as
    /// many rows puts them): behind every waiting append, into the narrow capture, or into slot 0 past
    /// [`NARROW_CAPTURE_ROWS`] rows. A pass whose append waits ([`Self::before_pass`]) captures into the narrow capture
    /// too, so a replay of the graph is its pass either way.
    ///
    /// # Errors
    /// A driver refusal of a waiting append queued.
    pub(crate) fn before_recording(&mut self, stream: &Stream, rows: usize) -> R<()> {
        self.defer = false;
        self.queue_waiting(stream)?;
        self.capture_to = if rows > narrow_rows(self.capture_rows) {
            CaptureTo::Slot {
                slot: 0,
                waits: false,
            }
        } else {
            CaptureTo::Narrow
        };
        Ok(())
    }

    /// **Queues every waiting append** on `stream`, oldest first (before a draft, and before a pass that is not a prompt's).
    ///
    /// # Errors
    /// A driver refusal: the seats of the append refused draft nothing until they start again, and those of every append
    /// still waiting.
    pub(crate) fn queue_waiting(&mut self, stream: &Stream) -> R<()> {
        while !self.waiting.is_empty() {
            self.queue_oldest(stream)?;
        }
        Ok(())
    }

    /// **The lowest prompt slot no waiting append reads**, the oldest waiting appends queued on `stream` until one is (the
    /// first slot is always mapped, so one is).
    fn free_slot(&mut self, stream: &Stream) -> R<usize> {
        self.free_slot_from(stream, 0, || {})?
            .ok_or_else(|| refused("no drafter prompt slot is free"))
    }

    /// **The lowest mapped prompt slot from `lowest` that no waiting append reads and no cut prompt pass holds**
    /// ([`Self::held`]), else the lowest such slot the budget maps now, the oldest waiting appends queued on `stream` until
    /// one is; `None` where none is and nothing waits.
    fn free_slot_from(
        &mut self,
        stream: &Stream,
        lowest: usize,
        mut start: impl FnMut(),
    ) -> R<Option<usize>> {
        loop {
            let free: Vec<usize> = (lowest..self.slots.len())
                .filter(|slot| {
                    self.held != Some(*slot)
                        && self.waiting.iter().all(|append| append.slot != *slot)
                })
                .collect();
            if let Some(&slot) = free.iter().find(|slot| self.slot_mapped(**slot)) {
                return Ok(Some(slot));
            }
            if let Some(&slot) = free.first() {
                start();
                if self.map_slot(slot) {
                    return Ok(Some(slot));
                }
            }
            if self.waiting.is_empty() {
                return Ok(None);
            }
            start();
            self.queue_oldest(stream)?;
        }
    }

    /// Whether prompt slot `slot`'s span is mapped.
    fn slot_mapped(&self, slot: usize) -> bool {
        self.slot_region
            .is_mapped(slot * self.slot_stride, self.slot_stride)
    }

    /// **Maps prompt slot `slot`'s span**, a record of `P` where the region draws on a budget, taken only from the room the
    /// account's promises and a granule beside them leave (`take_ring_room`, a ring's rule: a slot never takes a promised
    /// block's bytes): `false`, nothing mapped, where the budget or the card has no room for it.
    fn map_slot(&mut self, slot: usize) -> bool {
        let (at, bytes) = (slot * self.slot_stride, self.slot_stride);
        let account = self.slot_region.account().cloned();
        let slack = account.as_ref().map_or(0, |account| account.granule());
        let region = &mut self.slot_region;
        crate::engine::take_ring_room(account.as_deref(), bytes as u64, slack, || {
            let mapped = region.map(at, bytes).is_ok();
            if !mapped {
                let _ = region.take_budget_shortfall();
            }
            mapped
        })
    }

    /// **The prompt slots past the first that are records of `P` and that nothing reads**: mapped and held by no cut pass,
    /// beside a target under the one budget (none beside one with no budget, whose slots are the drafter's own); with
    /// `queued` (the room road's count, whose give queues every waiting append first) a slot only waiting appends read is
    /// one too, else it is not.
    fn spare_slots(&self, queued: bool) -> Vec<usize> {
        if self.slot_region.account().is_none() {
            return Vec::new();
        }
        (1..self.slots.len())
            .filter(|slot| {
                self.slot_mapped(*slot)
                    && self.held != Some(*slot)
                    && (queued || self.waiting.iter().all(|append| append.slot != *slot))
            })
            .collect()
    }

    /// **Whether a prompt pass cut at a layer's end can capture past the first slot** (ABI 80,
    /// [`Self::before_kept_pass`]): a free slot past it mapped or mapped now, the oldest waiting appends queued on `stream`
    /// until one is. A pass that finds none runs whole.
    ///
    /// # Errors
    /// A driver refusal of a waiting append queued.
    pub(crate) fn holds_a_kept_slot(&mut self, stream: &Stream, start: impl FnMut()) -> R<bool> {
        Ok(self.free_slot_from(stream, 1, start)?.is_some())
    }

    /// **What the budget must have free for a cut pass's capture** ([`Self::holds_a_kept_slot`]): a slot beside the account's
    /// promises, as [`Self::map_slot`] asks it; zero where a slot past the first is mapped or the drafter draws on no budget.
    pub(crate) fn kept_slot_room(&self) -> u64 {
        let mapped = (1..self.slots.len()).any(|slot| self.slot_mapped(slot));
        let Some(account) = self.slot_region.account().filter(|_| !mapped) else {
            return 0;
        };
        let held = account.held_ahead();
        let slack = if held == 0 { 0 } else { account.granule() };
        self.slot_stride as u64 + held + slack
    }

    /// **Where a narrow pass of `rows` rows and `items` item bytes waits** (`(slot, first f32 row, first item byte)`): after
    /// the narrow passes packed in the slot they pack into, where its rows and items still fit and no prompt pass's capture
    /// shares it, else from the start of a free slot (the oldest waiting appends queued on `stream` first where none is).
    /// `None` where a slot holds fewer `f32` rows than the pass.
    fn pack_place(
        &mut self,
        stream: &Stream,
        rows: usize,
        items: usize,
    ) -> R<Option<(usize, usize, usize)>> {
        let room = self.capture_rows / 2;
        if rows > room || items > ITEMS_BYTES {
            return Ok(None);
        }
        if let Some((slot, row, item)) = self.packing {
            let shared = self
                .waiting
                .iter()
                .any(|append| append.slot == slot && append.packed.is_none());
            let packed = self
                .waiting
                .iter()
                .any(|append| append.slot == slot && append.packed.is_some());
            if packed
                && !shared
                && self.held != Some(slot)
                && row + rows <= room
                && item + items <= ITEMS_BYTES
            {
                return Ok(Some((slot, row, item)));
            }
        }
        let slot = self.free_slot(stream)?;
        Ok(Some((slot, 0, 0)))
    }

    /// Queues the oldest waiting append on `stream` (none where every seat it writes holds no context now); a refusal forgets
    /// the seats of every waiting append.
    fn queue_oldest(&mut self, stream: &Stream) -> R<()> {
        let Some(append) = self.waiting.pop_front() else {
            return Ok(());
        };
        if append
            .seats
            .iter()
            .all(|seat| self.contexts.held(*seat).is_none())
        {
            return Ok(());
        }
        if !append.dropped.is_empty()
            && let Err(error) = self.drop_items(&append, stream)
        {
            for seat in std::iter::once(append)
                .chain(std::mem::take(&mut self.waiting))
                .flat_map(|append| append.seats)
            {
                self.contexts.forget(seat);
            }
            return Err(error);
        }
        let slot = &self.slots[append.slot];
        let (capture, at) = match append.packed {
            Some(row) => (
                CaptureTo::Packed {
                    slot: append.slot,
                    row,
                },
                row,
            ),
            None => (
                CaptureTo::Slot {
                    slot: append.slot,
                    waits: true,
                },
                0,
            ),
        };
        let queued = view(&slot.positions, at * 4, append.rows * 4).and_then(|positions| {
            self.queue_append(
                stream,
                (capture, append.rows as u32),
                (&positions, &slot.items),
                &append.spans,
            )
        });
        if queued.is_err() {
            for append in std::iter::once(append).chain(std::mem::take(&mut self.waiting)) {
                for seat in append.seats {
                    self.contexts.forget(seat);
                }
            }
        }
        queued
    }

    /// **Appends a pass's rows to their seats' contexts** behind the pass: `rows` are the pass's rows in its order (each
    /// seat's consecutive positions together), `staging` the engine's uploads. A run that does not continue its seat's
    /// context leaves that seat drafting nothing (the shared plan); nothing is queued where no run continues. The plan, the
    /// table rows and the uploads are queued on `stream` now; the launches too, or, for a pass whose capture waits
    /// ([`Self::before_pass`]), at the drafter's next use. The uploads begun are sealed on every answer.
    pub(crate) fn append(
        &mut self,
        rows: &[StepRow],
        staging: &mut crate::row_staging::RowStaging,
        stream: &Stream,
    ) -> R<()> {
        let m = rows.len();
        if m == 0 || m > self.capture_rows {
            // a pass wider than the capture: its seats' contexts have a gap now
            for row in rows {
                self.forget(row.slot as usize);
            }
            return Ok(());
        }
        let mut runs: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            let (seat, position) = (row.slot as usize, row.position as usize);
            match runs.last_mut() {
                Some((held, first, length, _)) if *held == seat && *first + *length == position => {
                    *length += 1;
                }
                _ => runs.push((seat, position, 1, index)),
            }
        }
        // a run from position zero starts its seat's context again
        for &(seat, first, _, _) in &runs {
            if first == 0 {
                self.drop_waiting(seat);
            }
        }
        // the extents the runs' blocks and rings may take, backed first (a seat left out of drafting opens nothing)
        let drafting = || {
            runs.iter()
                .filter(|&&(seat, ..)| !self.contexts.left_out(seat))
        };
        let wanted = self.contexts.blocks_for(
            drafting()
                .map(|&(seat, first, rows, _)| (seat, first + rows + DRAFT_BLOCK, first == 0)),
        );
        let rings = self
            .contexts
            .ring_blocks_for(drafting().map(|&(seat, first, rows, _)| (seat, first, first + rows)));
        self.back_blocks(wanted, rings);
        staging.begin(stream).map_err(fail)?;
        let staged = self.stage_append(rows, &runs, staging, stream);
        let sealed = staging.seal(stream).map_err(fail);
        let Some(staged) = staged? else {
            return sealed;
        };
        sealed?;
        let StagedAppend {
            planned,
            spans: mut layer_spans,
            items,
            segment_seats,
            seats,
            packed,
        } = staged;
        let capture = self.capture_to;
        if let Some((slot, row, item)) = packed {
            // the narrow capture's taps behind the pass, into the slot's `f32` rows from `row`
            let d = self.shape.model_dim;
            let narrow = narrow_rows(self.capture_rows);
            for tap in 0..self.shape.target_layers.len() {
                let from = view(&self.work.capture, tap * narrow * d * 4, m * d * 4)?;
                let to = view(
                    &self.slots[slot].capture,
                    tap * self.capture_rows * d * 2 + row * d * 4,
                    m * d * 4,
                )?;
                from.copy_to_async(&to, stream).map_err(fail)?;
            }
            for span in &mut layer_spans {
                span.0 += item / 32;
            }
            self.packing = Some((slot, row + m, item + items.len()));
            self.waiting.push_back(WaitingAppend {
                slot,
                packed: Some(row),
                rows: m,
                spans: layer_spans,
                seats,
                items: (items, item),
                segment_seats,
                dropped: Vec::new(),
            });
        } else if let CaptureTo::Slot { slot, waits: true } = capture {
            self.waiting.push_back(WaitingAppend {
                slot,
                packed: None,
                rows: m,
                spans: layer_spans,
                seats,
                items: (items, 0),
                segment_seats,
                dropped: Vec::new(),
            });
        } else {
            let positions = view(&self.work.positions, 0, m * 4)?;
            self.queue_append(
                stream,
                (capture, m as u32),
                (&positions, &self.work.items),
                &layer_spans,
            )?;
        }
        self.contexts.appended(&planned);
        Ok(())
    }

    /// **The part of [`Self::append`] inside its uploads** (`staging` begun, sealed by the caller on every answer): the
    /// plan and its table rows, the positions and items put, and where a narrow pass whose seats asked no draft waits;
    /// `None` where no run continues its seat's context.
    fn stage_append(
        &mut self,
        rows: &[StepRow],
        runs: &[(usize, usize, usize, usize)],
        staging: &mut crate::row_staging::RowStaging,
        stream: &Stream,
    ) -> R<Option<StagedAppend>> {
        let m = rows.len();
        let planned: Vec<ContextAppend> = {
            let Self {
                contexts,
                table,
                mirror,
                ..
            } = self;
            contexts.plan_append(runs, &mut |at, bytes| {
                write_row((table, mirror), Some((&mut *staging, stream)), at, bytes)
            })
        };
        if planned.is_empty() {
            return Ok(None);
        }
        // a sliding layer's rows go to the seat's ring: a long run's last rows only (`window_skip`), through its ring row.
        // Asked before the append's positions and items are put: a seat with no ring row leaves every planned seat
        // drafting nothing until it starts again, and the staging sealed with the table rows `plan_append` put. Those rows
        // are the mirror's own and harmless: a forgotten seat's row is read by no pass until its next start writes it again
        let ring_runs = match planned
            .iter()
            .map(|run| {
                let at = self.ring_entry(run.seat, run.mapped.at() / 4)?;
                let skip = if self.contexts.rings() {
                    run.window_skip
                } else {
                    0
                };
                Ok((run.row + skip, run.rows - skip, at, run.first + skip))
            })
            .collect::<R<Vec<_>>>()
        {
            Ok(runs) => runs,
            Err(error) => {
                for run in &planned {
                    self.forget(run.seat);
                }
                return Err(error);
            }
        };
        let positions: Vec<u8> = rows
            .iter()
            .flat_map(|row| row.position.to_le_bytes())
            .collect();
        // the seat of each segment, full then ring, in the items' order: a seat let go while the append waits has its
        // segments' items written no row ([`Self::queue_oldest`])
        let seats_of = |runs: &mut dyn Iterator<Item = (usize, (usize, usize, usize, usize))>| {
            runs.flat_map(|(seat, run)| {
                std::iter::repeat_n(seat, Self::segments(std::iter::once(run)).len())
            })
            .collect::<Vec<usize>>()
        };
        let full_runs: Vec<(usize, usize, usize, usize)> = planned
            .iter()
            .map(|run| (run.row, run.rows, run.mapped.at() / 4, run.first))
            .collect();
        let segment_seats = (
            seats_of(
                &mut planned
                    .iter()
                    .map(|run| run.seat)
                    .zip(full_runs.iter().copied()),
            ),
            seats_of(
                &mut planned
                    .iter()
                    .map(|run| run.seat)
                    .zip(ring_runs.iter().copied()),
            ),
        );
        let segments = Self::segments(full_runs);
        let ring_segments = Self::segments(ring_runs);
        let (items, spans) = self.items(&segments, &ring_segments)?;
        let mut seats: Vec<usize> = planned.iter().map(|run| run.seat).collect();
        seats.dedup();
        // a narrow pass whose seats asked no draft waits packed in a slot; one no slot can hold runs now, behind every
        // append that waits
        let capture = self.capture_to;
        let mut packed = None;
        if self.defer && capture == CaptureTo::Narrow {
            match self.pack_place(stream, m, items.len())? {
                Some(place) => packed = Some(place),
                None => self.queue_waiting(stream)?,
            }
        }
        let (slot, (positions_at, items_at)) = match (packed, capture) {
            (Some((slot, row, item)), _) => (Some(slot), (row * 4, item)),
            (None, CaptureTo::Slot { slot, waits: true }) => (Some(slot), (0, 0)),
            _ => (None, (0, 0)),
        };
        let (positions_buffer, items_buffer) = match slot {
            Some(slot) => (&self.slots[slot].positions, &self.slots[slot].items),
            None => (&self.work.positions, &self.work.items),
        };
        staging
            .put(
                &view(positions_buffer, positions_at, positions.len())?,
                &positions,
                stream,
            )
            .map_err(fail)?;
        staging
            .put(&view(items_buffer, items_at, items.len())?, &items, stream)
            .map_err(fail)?;
        Ok(Some(StagedAppend {
            planned,
            spans,
            items,
            segment_seats,
            seats,
            packed,
        }))
    }

    /// **The launches of an append** of `m` rows captured at `capture`, its positions and its items in `positions` and
    /// `items` (`spans`, each layer's, [`Self::items`]): `fc` over the six taps (on the matrix unit over a slot's half taps,
    /// as over the narrow capture's `f32` rows rounded to half), `hidden_norm`, and each layer's context key and value
    /// products, key norm, rotary and writes.
    fn queue_append(
        &self,
        stream: &Stream,
        (capture, m): (CaptureTo, u32),
        (positions, items): (&DeviceView<'_>, &DeviceBuffer),
        spans: &[LayerItems],
    ) -> R<()> {
        if capture == CaptureTo::Nothing {
            return Err(refused("an append of a pass that captured nothing"));
        }
        let d = self.shape.model_dim;
        let w = &self.work;
        let rows = m as usize;
        for index in 0..self.shape.target_layers.len() {
            let target = if index == 0 { &w.accumulated } else { &w.part };
            let matrix = (DFlashMatrix::Context, index);
            match capture {
                CaptureTo::Narrow => {
                    let narrow = narrow_rows(self.capture_rows);
                    let input = view(&w.capture, index * narrow * d * 4, rows * d * 4)?;
                    self.product(stream, matrix, Arg::View(&input), Arg::Ptr(target), m)?;
                }
                CaptureTo::Slot { slot, .. } if self.token_taps()? => {
                    let [codes, sums, scales] = self.slot_codes(slot, index, rows)?;
                    let codes = [Arg::View(&codes), Arg::View(&sums), Arg::View(&scales)];
                    self.token_tile(stream, matrix, codes, Arg::Ptr(target), m)?;
                }
                CaptureTo::Slot { slot, .. } => {
                    let input = view(
                        &self.slots[slot].capture,
                        index * self.capture_rows * d * 2,
                        rows * d * 2,
                    )?;
                    self.half_product(stream, matrix, Arg::View(&input), Arg::Ptr(target), m)?;
                }
                CaptureTo::Packed { slot, row } => {
                    let input = view(
                        &self.slots[slot].capture,
                        index * self.capture_rows * d * 2 + row * d * 4,
                        rows * d * 4,
                    )?;
                    self.product(stream, matrix, Arg::View(&input), Arg::Ptr(target), m)?;
                }
                CaptureTo::Nothing => {}
            }
            if index > 0 {
                self.add(stream, &w.accumulated, &w.part, m * d as u32)?;
            }
        }
        let context_norm = self.vector(DFlashVector::ContextNorm, 0)?;
        self.rms(stream, (&w.accumulated, &w.normed), &context_norm, d, m)?;
        let kv_heads = self.shape.kv_heads as u32;
        // every layer's context key and value read the same normed rows: a `Q4_K` drafter's quantised once to per-token
        // codes, else rounded to half once (nothing else writes the codes or the half rows before the last layer's
        // products)
        let codes = if self.token_matrix(DFlashMatrix::ContextKey, 0)? {
            Some(self.quantize(stream, Arg::Ptr(&w.normed), d as u32, m)?)
        } else {
            self.to_half(stream, Arg::Ptr(&w.normed), Arg::Ptr(&w.half), m * d as u32)?;
            None
        };
        for layer in 0..self.shape.layers {
            for (kind, out) in [
                (DFlashMatrix::ContextKey, &w.key),
                (DFlashMatrix::ContextValue, &w.value),
            ] {
                if let Some(codes) = codes {
                    let codes = codes.map(Arg::Ptr);
                    self.token_tile(stream, (kind, layer), codes, Arg::Ptr(out), m)?;
                } else {
                    self.half_product(stream, (kind, layer), Arg::Ptr(&w.half), Arg::Ptr(out), m)?;
                }
            }
            let key_norm = self.vector(DFlashVector::KeyNorm, layer)?;
            self.rms(
                stream,
                (&w.key, &w.key_normed),
                &key_norm,
                self.shape.head_dim,
                m * kv_heads,
            )?;
            self.rotate(stream, (&w.key_normed, positions), kv_heads, m)?;
            let span = spans
                .get(layer)
                .copied()
                .ok_or_else(|| refused("a drafter append with no items for a layer"))?;
            self.append_layer(stream, (&w.key_normed, &w.value), (items, span))?;
        }
        Ok(())
    }

    /// **`seat` counts as one that asked a draft since its context began** (a test's mark, nothing asked): a lone chained
    /// step keeps its context, as a lone request's time gate keeps it.
    #[cfg(test)]
    pub(crate) fn asked_once_for_test(&mut self, seat: usize) {
        self.asked_once.insert(seat);
    }

    /// **`seats` ask a draft at their contexts' ends** (a test's ask, the shared plan's, nothing drafted): the next pass that
    /// carries them appends in line.
    #[cfg(test)]
    pub(crate) fn ask_for_test(&mut self, seats: &[usize]) {
        let requests: Vec<(usize, usize, u32)> = seats
            .iter()
            .filter_map(|&seat| Some((seat, self.contexts.held(seat)?, 0)))
            .collect();
        self.back_blocks(
            self.contexts.blocks_for_drafts(),
            self.contexts.ring_blocks_for_drafts(),
        );
        let Self {
            contexts,
            table,
            mirror,
            ..
        } = self;
        let _ = contexts.plan_draft(&requests, 1, &mut |at, bytes| {
            write_row((table, mirror), None, at, bytes)
        });
    }

    /// **Seat `seat`'s context over its first `positions`** as the card holds it (a test's read, after the card was waited):
    /// every layer's half keys then values, position by position through the seat's table row, a sliding layer's through
    /// its ring row and only over the window behind `positions` (what a ring keeps).
    #[cfg(test)]
    pub(crate) fn context_rows(&mut self, seat: usize, positions: usize) -> R<Vec<u8>> {
        let mapped = {
            let Self {
                contexts,
                table,
                mirror,
                ..
            } = self;
            contexts
                .row(seat, positions, &mut |at, bytes| {
                    write_row((table, mirror), None, at, bytes)
                })
                .map_err(fail)?
        };
        let row = self.shape.kv_width() * 2;
        let mut out = Vec::with_capacity(self.shape.layers * 2 * positions * row);
        for layer in 0..self.shape.layers {
            let (entry_at, from) = match self.contexts.window_row(seat) {
                Some(window) if self.ringed(layer) => (
                    window.at() / 4,
                    positions.saturating_sub(draft_contexts::DRAFT_RADIUS + 1),
                ),
                _ => (mapped.at() / 4, 0),
            };
            for arena in [&self.keys[layer], &self.values[layer]] {
                for position in from..positions {
                    let at = 4 * (entry_at + position / DRAFT_BLOCK);
                    let entry = u32::from_le_bytes(
                        self.mirror[at..at + 4]
                            .try_into()
                            .map_err(|_| refused("a table entry"))?,
                    ) as usize;
                    let physical = entry * DRAFT_BLOCK + position % DRAFT_BLOCK;
                    let mut bytes = vec![0_u8; row];
                    view(arena, physical * row, row)?
                        .read(&mut bytes)
                        .map_err(fail)?;
                    out.extend_from_slice(&bytes);
                }
            }
        }
        Ok(out)
    }

    /// **The drafter's append of the pass just queued** (`rows`, in its order), queued behind it on `stream` through
    /// `staging` (a prompt pass's launches at the drafter's next use), and the seats' steps noted (`chained` a chained
    /// pass). A refused append lets its seats' contexts go.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn follow(
        &mut self,
        rows: &[StepRow],
        chained: bool,
        staging: &mut crate::row_staging::RowStaging,
        stream: &Stream,
    ) -> R<()> {
        let mut seats: Vec<usize> = rows.iter().map(|row| row.slot as usize).collect();
        seats.dedup();
        for row in rows {
            let seat = row.slot as usize;
            if row.position == 0 {
                self.asked_once.remove(&seat);
            }
            if self.contexts.asked(seat) {
                self.asked_once.insert(seat);
            }
        }
        self.contexts.note_steps(&seats, chained);
        // a seat the host's gate held plain for the shared idle passes lets its context go (`DraftContexts::note_pass`)
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for row in rows {
            let seat = row.slot as usize;
            match runs.last_mut() {
                Some((last, count)) if *last == seat => *count += 1,
                _ => runs.push((seat, 1)),
            }
        }
        for seat in self.contexts.note_pass(&runs, false) {
            self.drop_waiting(seat);
        }
        // a seat that steps expects no draft until a verify's picks name one (`ServedModel::verify_kinds`, read after this
        // pass): a decode or prompt row, a chained row
        for seat in &seats {
            self.contexts.expect(*seat, None);
        }
        let appended = self.append(rows, staging, stream);
        if appended.is_err() {
            for seat in &seats {
                self.release(*seat);
            }
        }
        appended
    }

    /// **The proposals one draft pass picked**, noted in the shared bookkeeping (`DraftContexts::drafted`) and the asking
    /// requests' `answers` written.
    pub(crate) fn drafted(
        &mut self,
        requests: &[(usize, usize, u32)],
        pass: &[(usize, usize, u32)],
        picked: Vec<Vec<u32>>,
        answers: &mut [Vec<u32>],
    ) {
        self.contexts.drafted(requests, pass, picked, answers);
    }

    /// **The plan of a draft** of `want` proposals for `requests` (`(seat, position, anchor)`; the waiting appends queued
    /// first by the caller): the extents a draft's blocks and ring blocks may take backed, then the shared plan
    /// (`DraftContexts::plan_draft`): the answers already drafted and the seats to draft now.
    pub(crate) fn plan(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
    ) -> draft_contexts::DraftPlan {
        // the extents a draft's blocks may take, backed first (a drafting seat holds its ring)
        self.back_blocks(
            self.contexts.blocks_for_drafts(),
            self.contexts.ring_blocks_for_drafts(),
        );
        let Self {
            contexts,
            table,
            mirror,
            let_go,
            drawn,
            ..
        } = self;
        for &(seat, position, anchor) in requests {
            if !drawn.stands(seat, position, anchor) {
                contexts.drop_kept(seat);
            }
        }
        plan_leaving_out(contexts, let_go, requests, want, &mut |at, bytes| {
            write_row((table, mirror), None, at, bytes)
        })
    }

    /// **A draft pass's input rows written** (`f32`, a block a request: the program's own embedding of the block's ids),
    /// for a program whose word table is the host's.
    ///
    /// # Errors
    /// Rows past the hidden rows, or a driver refusal.
    pub(crate) fn write_hidden(&self, rows: &[u8]) -> R<()> {
        view(&self.work.hidden, 0, rows.len())?
            .write(rows)
            .map_err(fail)
    }

    /// **The `read` compact proposal rows normed by the drafter's output norm**, into its normed rows: what a head that
    /// reads `f32` rows takes (a program whose head norm is not the drafter's).
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn norm_proposals(&self, stream: &Stream, read: u32) -> R<&DeviceBuffer> {
        let output_norm = self.vector(DFlashVector::OutputNorm, 0)?;
        let w = &self.work;
        self.rms(
            stream,
            (&w.compact, &w.normed),
            &output_norm,
            self.shape.model_dim,
            read,
        )?;
        Ok(&w.normed)
    }

    /// The head's logits rows (on the card that runs the head).
    pub(crate) fn logits(&self) -> R<&DeviceBuffer> {
        self.work
            .head
            .as_ref()
            .map(|head| &head.logits)
            .ok_or_else(|| refused("a drafter share that runs no head"))
    }

    /// **The host half of a draft pass** over `drafting` (`(seat, position, anchor)`, each seat's context standing at its
    /// position): each seat's row of the table mapped through its block and two past it, its records (the full layers'
    /// through the row, the sliding layers' through the seat's ring row: a seat drafts only where it holds a ring,
    /// `DraftContexts::can_draft`) and its block's append items, and the ids (`[anchor, mask x (block - 1)]`) and positions
    /// of every row, written to the card at once (a draft waits for its picks anyway).
    ///
    /// # Errors
    /// A draft past the rotary tables, a row the pool cannot map, or a driver refusal.
    pub(crate) fn prepare_draft(&mut self, drafting: &[(usize, usize, u32)]) -> R<DraftLaunch> {
        let block = self.shape.block_size;
        let requests = drafting.len();
        let record_bytes = dk::DFLASH_PAGED_RECORD_WORDS as usize * 4;
        let mut records = vec![0_u8; RECORD_GROUPS * DRAFT_REQUESTS * record_bytes];
        let mut runs = Vec::with_capacity(requests);
        let mut ring_runs = Vec::with_capacity(requests);
        for (slot, &(seat, position, _)) in drafting.iter().enumerate() {
            if position + block > self.table_positions {
                return Err(refused("a draft past the drafter's rotary tables"));
            }
            let mapped = {
                let Self {
                    contexts,
                    table,
                    mirror,
                    ..
                } = &mut *self;
                contexts
                    .row(seat, position + 2 * DRAFT_BLOCK, &mut |at, bytes| {
                        write_row((table, mirror), None, at, bytes)
                    })
                    .map_err(fail)?
            };
            let entry_at = mapped.at() / 4;
            let ring_at = self.ring_entry(seat, entry_at)?;
            let seat_records = seat_records(&self.contexts, seat, position, (entry_at, ring_at));
            for (group, record) in seat_records.into_iter().enumerate() {
                let at = (group * DRAFT_REQUESTS + slot) * record_bytes;
                for (word, value) in record.into_iter().enumerate() {
                    records[at + 4 * word..at + 4 * word + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
            runs.push((slot * block, block, entry_at, position));
            ring_runs.push((slot * block, block, ring_at, position));
        }
        let segments = Self::segments(runs);
        let ring_segments = Self::segments(ring_runs);
        let (items, spans) = self.items(&segments, &ring_segments)?;
        let w = &self.work;
        let mask = self.shape.mask_token;
        let ids: Vec<u8> = drafting
            .iter()
            .flat_map(|(_, _, anchor)| {
                std::iter::once(*anchor)
                    .chain(std::iter::repeat_n(mask, block - 1))
                    .flat_map(u32::to_le_bytes)
            })
            .collect();
        let positions: Vec<u8> = drafting
            .iter()
            .flat_map(|(_, position, _)| {
                (0..block).flat_map(move |offset| ((position + offset) as u32).to_le_bytes())
            })
            .collect();
        // the uploads are made at once: a draft waits for its picks anyway
        view(&w.ids, 0, ids.len())?.write(&ids).map_err(fail)?;
        view(&w.positions, 0, positions.len())?
            .write(&positions)
            .map_err(fail)?;
        view(&w.records, 0, records.len())?
            .write(&records)
            .map_err(fail)?;
        view(&w.items, 0, items.len())?
            .write(&items)
            .map_err(fail)?;
        Ok(DraftLaunch {
            requests,
            block,
            spans,
        })
    }

    /// Reduce the output and down projections before convolution and residual addition.
    fn queue_dense_layers(
        &self,
        stream: &Stream,
        launch: &DraftLaunch,
        group: Option<&super::DenseRank>,
    ) -> R<()> {
        // a share's partial sum of `elements` values, the group's sum in place behind the launches before it
        let group_sum = |partial: &DeviceBuffer, elements: u32, stream: &Stream| -> R<()> {
            match group {
                Some(rank) => {
                    rank.exchange
                        .borrow_mut()
                        .all_reduce(partial, elements, Some(stream))
                }
                None => Ok(()),
            }
        };
        self.queue_draft_layers(stream, launch, &group_sum)
    }

    /// **The drafter's layers over a draft pass's rows** (the block's input rows already in its hidden rows): each layer
    /// a pre-norm layer, its block's keys and values written to the seats' contexts, its attention over every seat in one
    /// launch (`dflash_paged_attention_f16`: a sliding layer causal under its radius, a full layer non-causal over the
    /// seat's whole context and its block); a DFlash 2 drafter's mixer and MLP each wrapped in its two-tap convolution
    /// (`dflash_conv_f32`: the normed rows convolved before the products, the output convolved before its residual add,
    /// the coefficients the convolution's own product of the normed rows). `group_sum` adds a share's output and down
    /// products over a tensor group's ranks (nothing on one card).
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn queue_draft_layers(
        &self,
        stream: &Stream,
        launch: &DraftLaunch,
        group_sum: &dyn Fn(&DeviceBuffer, u32, &Stream) -> R<()>,
    ) -> R<()> {
        let shape = &self.shape;
        let d = shape.model_dim;
        let rows32 = launch.rows();
        let w = &self.work;
        let record_bytes = dk::DFLASH_PAGED_RECORD_WORDS as usize * 4;
        let scale = (1.0 / (shape.head_dim as f32).sqrt()).to_bits();
        for (layer, window) in shape.windows.iter().enumerate() {
            let input_norm = self.vector(DFlashVector::PreMixerNorm, layer)?;
            let post_norm = self.vector(DFlashVector::PreMlpNorm, layer)?;
            let query_norm = self.vector(DFlashVector::QueryNorm, layer)?;
            let key_norm = self.vector(DFlashVector::KeyNorm, layer)?;
            self.rms(stream, (&w.hidden, &w.normed), &input_norm, d, rows32)?;
            // the mixer's input: the normed rows, convolved where the drafter wraps its mixer
            let mixer_in = match &w.conv {
                Some(conv) => {
                    self.product(
                        stream,
                        (DFlashMatrix::MixerConv, layer),
                        Arg::Ptr(&w.normed),
                        Arg::Ptr(&conv.coef),
                        rows32,
                    )?;
                    let taps = self.vector(DFlashVector::MixerPreConv, layer)?;
                    self.conv(stream, (&w.normed, &taps, conv), rows32, 0)?;
                    &conv.out
                }
                None => &w.normed,
            };
            self.products(
                stream,
                Arg::Ptr(mixer_in),
                &[
                    ((DFlashMatrix::Query, layer), Arg::Ptr(&w.query)),
                    ((DFlashMatrix::Key, layer), Arg::Ptr(&w.key)),
                    ((DFlashMatrix::Value, layer), Arg::Ptr(&w.value)),
                ],
                rows32,
            )?;
            self.rms(
                stream,
                (&w.query, &w.query_normed),
                &query_norm,
                shape.head_dim,
                rows32 * shape.heads as u32,
            )?;
            self.rms(
                stream,
                (&w.key, &w.key_normed),
                &key_norm,
                shape.head_dim,
                rows32 * shape.kv_heads as u32,
            )?;
            let positions = view(&w.positions, 0, rows32 as usize * 4)?;
            self.rotate(
                stream,
                (&w.query_normed, &positions),
                shape.heads as u32,
                rows32,
            )?;
            self.rotate(
                stream,
                (&w.key_normed, &positions),
                shape.kv_heads as u32,
                rows32,
            )?;
            let span = launch
                .spans
                .get(layer)
                .copied()
                .ok_or_else(|| refused("a draft with no items for a layer"))?;
            self.append_layer(stream, (&w.key_normed, &w.value), (&w.items, span))?;
            let records = view(
                &w.records,
                usize::from(self.ringed(layer)) * DRAFT_REQUESTS * record_bytes,
                DRAFT_REQUESTS * record_bytes,
            )?;
            let c = dk::dflash_paged_attention_launch_config(
                shape.heads as u32,
                shape.kv_heads as u32,
                launch.block as u32,
                launch.requests as u32,
            );
            let (causal, radius) = match window {
                Some(radius) if self.non_causal => (2, *radius as u32),
                Some(radius) => (1, *radius as u32),
                None => (0, 0),
            };
            self.kernels.attention.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&w.query_normed),
                    Arg::Ptr(&self.keys[layer]),
                    Arg::Ptr(&self.values[layer]),
                    Arg::Ptr(&w.attended),
                    Arg::Ptr(&self.table),
                    Arg::View(&records),
                    Arg::U32(shape.heads as u32),
                    Arg::U32(shape.kv_heads as u32),
                    Arg::U32(launch.block as u32),
                    Arg::U32(causal),
                    Arg::U32(radius),
                    Arg::U32(scale),
                ],
                Some(stream),
            )?;
            self.product(
                stream,
                (DFlashMatrix::Output, layer),
                Arg::Ptr(&w.attended),
                Arg::Ptr(&w.projected),
                rows32,
            )?;
            group_sum(&w.projected, rows32 * d as u32, stream)?;
            self.residual(stream, (DFlashVector::MixerPostConv, layer), rows32)?;
            self.rms(stream, (&w.hidden, &w.normed), &post_norm, d, rows32)?;
            let mlp_in = match &w.conv {
                Some(conv) => {
                    self.product(
                        stream,
                        (DFlashMatrix::MlpConv, layer),
                        Arg::Ptr(&w.normed),
                        Arg::Ptr(&conv.coef),
                        rows32,
                    )?;
                    let taps = self.vector(DFlashVector::MlpPreConv, layer)?;
                    self.conv(stream, (&w.normed, &taps, conv), rows32, 0)?;
                    &conv.out
                }
                None => &w.normed,
            };
            self.products(
                stream,
                Arg::Ptr(mlp_in),
                &[
                    ((DFlashMatrix::Gate, layer), Arg::Ptr(&w.gate)),
                    ((DFlashMatrix::Up, layer), Arg::Ptr(&w.up)),
                ],
                rows32,
            )?;
            let n = rows32 * shape.hidden_dim as u32;
            self.kernels.silu.launch(
                [n.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(&w.gate),
                    Arg::Ptr(&w.up),
                    Arg::Ptr(&w.activated),
                    Arg::U32(n),
                ],
                Some(stream),
            )?;
            self.product(
                stream,
                (DFlashMatrix::Down, layer),
                Arg::Ptr(&w.activated),
                Arg::Ptr(&w.projected),
                rows32,
            )?;
            group_sum(&w.projected, rows32 * d as u32, stream)?;
            self.residual(stream, (DFlashVector::MlpPostConv, layer), rows32)?;
        }
        Ok(())
    }

    /// **A block's output added to the hidden rows**: the projected rows, convolved first by the convolution's `taps`
    /// (`MixerPostConv` or `MlpPostConv` of the layer, the coefficients' second side) where the drafter wraps its blocks.
    fn residual(&self, stream: &Stream, taps: (DFlashVector, usize), rows: u32) -> R<()> {
        let w = &self.work;
        let n = rows * self.shape.model_dim as u32;
        match &w.conv {
            Some(conv) => {
                let taps = self.vector(taps.0, taps.1)?;
                self.conv(stream, (&w.projected, &taps, conv), rows, 2)?;
                self.add(stream, &w.hidden, &conv.out, n)
            }
            None => self.add(stream, &w.hidden, &w.projected, n),
        }
    }

    /// **The two-tap convolution of `rows` rows of `input`** (`dflash_conv_f32`) into the convolution's output rows: each
    /// channel `taps`' two weights plus the row's coefficients of side `side` (0 before the block, 2 after it), the row
    /// before it zero at each block's first row.
    fn conv(
        &self,
        stream: &Stream,
        (input, taps, conv): (&DeviceBuffer, &DeviceView<'_>, &ConvWork),
        rows: u32,
        side: u32,
    ) -> R<()> {
        let kernel = self
            .kernels
            .conv
            .as_ref()
            .ok_or_else(|| refused("a convolution of a drafter without one"))?;
        let shape = &self.shape;
        let channels = shape.model_dim as u32;
        let groups = channels / shape.conv_group as u32;
        let c = dk::dflash_conv_launch_config(rows, channels).ok_or("the drafter's conv launch")?;
        kernel.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(input),
                Arg::View(taps),
                Arg::Ptr(&conv.coef),
                Arg::Ptr(&conv.out),
                Arg::U32(rows),
                Arg::U32(channels),
                Arg::U32(shape.conv_rows() as u32),
                Arg::U32(groups),
                Arg::U32(side * groups),
                Arg::U32(shape.block_size as u32 - 1),
                Arg::U32(shape.conv_group.trailing_zeros()),
            ],
            Some(stream),
        )?;
        Ok(())
    }

    /// **Every request's `want` proposal rows side by side** in the compact rows (each block's rows past its anchor).
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn compact(&self, stream: &Stream, requests: usize, want: usize) -> R<()> {
        let d = self.shape.model_dim;
        let block = self.shape.block_size;
        let w = &self.work;
        for slot in 0..requests {
            let from = view(&w.hidden, (slot * block + 1) * d * 4, want * d * 4)?;
            let to = view(&w.compact, slot * want * d * 4, want * d * 4)?;
            let words = (want * d) as u32;
            self.kernels.copy.launch(
                [words.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &[Arg::View(&from), Arg::View(&to), Arg::U32(words)],
                Some(stream),
            )?;
        }
        Ok(())
    }

    /// **The selector's inputs of `read` proposal rows** (a DFlash 2 drafter's, queued behind the head): each row's
    /// projection `SelectorProjection · rows` and the sixteen largest of its `logits` (`top_candidates_f32`, `vocabulary`
    /// columns a row), for [`Self::walk`] once the card is waited for.
    ///
    /// # Errors
    /// A drafter with no selector, or a driver refusal.
    pub(crate) fn queue_selector(
        &self,
        stream: &Stream,
        (rows, logits): (&DeviceBuffer, &DeviceBuffer),
        read: u32,
        vocabulary: u32,
    ) -> R<()> {
        let (Some(selector), Some(top)) = (&self.work.selector, &self.kernels.top) else {
            return Err(refused("a selector of a drafter without one"));
        };
        self.product(
            stream,
            (DFlashMatrix::SelectorProjection, 0),
            Arg::Ptr(rows),
            Arg::Ptr(&selector.selected),
            read,
        )?;
        let c = top_candidates::launch_config(read).ok_or("the drafter's top candidates launch")?;
        top.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(logits),
                Arg::Ptr(&selector.indices),
                Arg::Ptr(&selector.values),
                Arg::U32(vocabulary),
            ],
            Some(stream),
        )?;
        Ok(())
    }

    /// **The selector's paths** of `want` proposals from each of `anchors` (the card waited for after
    /// [`Self::queue_selector`]): each proposal the candidate of its row whose logit and pairwise score with the token
    /// before it (the codebooks') is largest, or, under the request's draw in `draws` (ABI 46), drawn from the row's sixteen
    /// with its record beside it (`tenta_pool_runtime::selector::walk_paths_drawn`, every backend's one walk).
    ///
    /// # Errors
    /// A drafter with no selector, or a driver refusal.
    pub(crate) fn walk(
        &self,
        anchors: &[u32],
        draws: &[Option<SamplingParamsRepr>],
        want: usize,
    ) -> R<tenta_pool_runtime::selector::DrawnPaths> {
        let selector = self
            .work
            .selector
            .as_ref()
            .ok_or_else(|| refused("a selector of a drafter without one"))?;
        let rank = self.shape.selector.map_or(0, |selector| selector.rank);
        let read = anchors.len() * want;
        let words = |buffer: &DeviceBuffer, count: usize| -> R<Vec<u8>> {
            let mut bytes = vec![0_u8; count * 4];
            view(buffer, 0, bytes.len())?
                .read(&mut bytes)
                .map_err(fail)?;
            Ok(bytes)
        };
        let floats = |bytes: Vec<u8>| -> Vec<f32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect()
        };
        let hidden = floats(words(&selector.selected, read * rank)?);
        let candidates = read * top_candidates::CANDIDATES;
        let values = floats(words(&selector.values, candidates)?);
        let indices: Vec<u32> = words(&selector.indices, candidates)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        Ok(tenta_pool_runtime::selector::walk_paths_drawn(
            anchors,
            draws,
            want,
            rank,
            (&indices, &values),
            &hidden,
            (&selector.predecessor, &selector.successor),
        ))
    }

    /// A layer's appends of its items (in `items`, `(first, segments)`: its key items from `first`, its value items after
    /// them, [`Self::items`]): its keys from `keys` and its values from `values`.
    fn append_layer(
        &self,
        stream: &Stream,
        (keys, values): (&DeviceBuffer, &DeviceBuffer),
        (items, (first, segments)): (&DeviceBuffer, LayerItems),
    ) -> R<()> {
        if segments == 0 {
            return Ok(());
        }
        let kv = self.shape.kv_width() as u32;
        let c = dk::dflash_append_launch_config(DRAFT_BLOCK as u32, kv)
            .ok_or("the drafter's append launch")?;
        for (kind, source) in [(0_usize, keys), (1, values)] {
            self.kernels.append.launch(
                [c.grid[0], segments as u32, 1],
                c.block,
                0,
                &[
                    Arg::Ptr(source),
                    Arg::Ptr(items),
                    Arg::U32(kv),
                    Arg::U32((first + kind * segments) as u32),
                ],
                Some(stream),
            )?;
        }
        Ok(())
    }
}

/// A whole pool without an account is a fixed holding. An account change
/// must not credit the new pool with any previous account's maps.
fn on_pool(
    pool: &Arc<tenta_cache::device_ledger::Account>,
    owner: Option<&Arc<tenta_cache::device_ledger::Account>>,
    mapped: usize,
    fixed: usize,
) -> u64 {
    if owner.is_some_and(|owner| Arc::ptr_eq(pool, owner)) {
        mapped.saturating_sub(fixed) as u64
    } else {
        0
    }
}

/// **The layered programs that draft** (Gemma 4's and Muse Glimmer's): each holds its drafter beside its layers.
impl super::DenseProgram {
    /// The program's drafter slot, `None` for a program that drafts with none (the Llama program).
    fn drafter_slot(&self) -> Option<&Option<Box<LayeredDrafter>>> {
        match self {
            Self::Gemma4(gemma) => Some(&gemma.drafter),
            Self::MuseGlimmer(muse) => Some(&muse.drafter),
            Self::Llama(_) => None,
        }
    }

    /// The program's drafter slot, to change.
    fn drafter_slot_mut(&mut self) -> Option<&mut Option<Box<LayeredDrafter>>> {
        match self {
            Self::Gemma4(gemma) => Some(&mut gemma.drafter),
            Self::MuseGlimmer(muse) => Some(&mut muse.drafter),
            Self::Llama(_) => None,
        }
    }

    /// The layers the program's pass walks: a tap past them is refused, and a cut pass stops short of them.
    fn drafted_layers(&self) -> usize {
        match self {
            Self::Gemma4(gemma) => gemma.layer_count(),
            Self::MuseGlimmer(muse) => muse.layer_count(),
            Self::Llama(_) => 0,
        }
    }
}

impl super::DenseEngine {
    /// **Attaches a layered program's drafter** whose projections are resident as `projections`: every later pass
    /// captures its layers and appends its rows.
    ///
    /// - **Gemma 4's** (ADR-0016 amendment of 2026-12-07): a tensor group's rank attaches its share (`DrafterShare` of its
    ///   rank in its group, vLLM's layout): the residual it captures is the group's whole one, so its appends need no
    ///   exchange, and its draft pass meets its peers at the group's exchange
    ///   ([`TensorGroup::layered_draft`](crate::tp::TensorGroup)). Refused by name for a model whose prefill skips layers.
    /// - **Muse Glimmer's** (ADR-0016 amendment of 2026-12-19): Meta's DFlash 2 drafter (every layer sliding, a selector),
    ///   its projections Meta's INT4 GGUF's `Q4_K` on the per-token INT8 tile on one card or a group, or the BF16 assistant's `Q8_0` on one card;
    ///   its draft reads the program's raw word rows and its untied head on the token tile ([`Self::muse_glimmer_draft_pass`]).
    ///
    /// Refused by name for any other program and figures that are not the model's. A graph recorded before has no capture in
    /// it: the set is cleared.
    ///
    /// # Errors
    /// The refusals above, or a driver refusal.
    pub(crate) fn attach_layered_drafter(
        &mut self,
        shape: &DFlashShape,
        projections: DFlashEncoding,
        image: &[u8],
    ) -> R<()> {
        self.prepare_layered_drafter(shape, projections, image)?();
        Ok(())
    }

    /// Build beside the live drafter. Only invoking the returned installation
    /// invalidates a cut and its graphs. Dropping it releases the new resources.
    pub(crate) fn prepare_layered_drafter(
        &mut self,
        shape: &DFlashShape,
        projections: DFlashEncoding,
        image: &[u8],
    ) -> R<impl FnOnce() + '_> {
        let (hidden, vocabulary, layers) = {
            let dense = self.program.shape();
            (
                dense.hidden,
                dense.vocabulary,
                self.program.drafted_layers(),
            )
        };
        let products = match &self.program {
            super::DenseProgram::Gemma4(gemma) => {
                if self.group.is_some() && projections != DFlashEncoding::Q8_0 {
                    return Err(refused("grouped Gemma 4 requires Q8_0 projections"));
                }
                if !shape.has_layer_windows() {
                    return Err(refused(
                        "Gemma 4's drafter is a drafter whose layers attend under their own windows",
                    ));
                }
                if gemma.skip_from < layers {
                    return Err(refused(
                        "Gemma 4's drafter drafts beside a model with no shared-key layers",
                    ));
                }
                DrafterProducts {
                    projections,
                    token_head: false,
                }
            }
            super::DenseProgram::MuseGlimmer(_) => {
                if shape.selector.is_none()
                    || !layered_shape(shape).0.every_layer_slides()
                    || shape.radius + 1 < shape.block_size
                {
                    return Err(refused(
                        "Muse Glimmer's drafter is a DFlash 2 drafter whose every layer attends under one radius and that \
                         selects its paths",
                    ));
                }
                DrafterProducts::muse_glimmer(projections)
            }
            super::DenseProgram::Llama(_) => {
                return Err(refused(
                    "the DFlash drafter is not built for the dense engine's Llama program",
                ));
            }
        };
        if shape.model_dim != hidden as usize
            || shape.vocabulary != vocabulary
            || shape
                .target_layers
                .iter()
                .any(|layer| *layer as usize >= layers)
        {
            return Err(refused(
                "the drafter's width, vocabulary or captured layers are not this model's",
            ));
        }
        let share = self
            .group
            .as_ref()
            .map_or((0, 1), |rank| (rank.rank, rank.exchange.borrow().ranks()));
        let (seats, rows, window) = (
            self.limits.seats,
            self.limits.max_rows,
            self.limits.max_blocks * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
        );
        let card = self.card.clone();
        // a replacement holds both drafters while the new one is built: admitted before any effect
        if self.layered_drafter().is_some() {
            let new_bytes = drafter_device_bytes(
                shape,
                products,
                (seats, rows, window),
                share,
                card.info().integrated,
                self.ledger.is_some(),
            )?;
            replacement_fits(
                true,
                new_bytes,
                replacement_room(&card, self.ledger.as_ref())?,
            )?;
        }
        let mut drafter = LayeredDrafter::new(
            &card,
            shape,
            (image, products),
            (seats, rows, window),
            share,
        )?;
        drafter.draw_contexts_on(&card, self.ledger.as_ref())?;
        let built = Box::new(drafter);
        let cut = &mut self.prompt_cut;
        let graphs = &mut self.graph_set;
        let slot = self
            .program
            .drafter_slot_mut()
            .ok_or_else(|| refused("a program that drafts with no drafter"))?;
        Ok(move || {
            cut.forget_kept();
            if let Some(old) = slot.as_mut() {
                old.release_kept();
            }
            graphs.clear();
            *slot = Some(built);
        })
    }

    /// The context and ring arenas and deferred slots backed by this
    /// target's pool now. Slot zero is charged at drafter construction.
    /// Read the buffers again after every trim, replacement or detach.
    pub(crate) fn layered_drafter_pool_mapped(&self) -> u64 {
        let (Some(pool), Some(d)) = (&self.ledger, self.layered_drafter()) else {
            return 0;
        };
        let slots = on_pool(
            pool,
            d.slot_region.account(),
            d.slot_region.mapped_bytes(),
            d.slot_stride,
        );
        d.arenas.iter().fold(slots, |bytes, arena| {
            bytes.saturating_add(on_pool(pool, arena.account(), arena.mapped_bytes(), 0))
        })
    }

    /// **The bytes of `P` Gemma 4's drafter's contexts of the promised seats still want mapped** (`promised`, each seat's
    /// promised positions; the one-pool rule of 2026-12-08, as AMD's `drafter_records_wanted`): zero without a drafter or
    /// with its pool mapped whole.
    #[must_use]
    pub(crate) fn layered_drafter_contexts_wanted(&self, promised: &[usize]) -> u64 {
        self.layered_drafter()
            .map_or(0, |drafter| drafter.record_bytes_wanted(promised))
    }

    /// **Backs Gemma 4's drafter's contexts of the promised seats now** (at a promise, so no pass maps them): `false` where
    /// the budget refused an extent; `true` without a drafter.
    pub(crate) fn back_layered_drafter_contexts(&mut self, promised: &[usize]) -> bool {
        self.layered_drafter_mut()
            .is_none_or(|drafter| drafter.back_promised(promised))
    }

    /// The bytes of `P` Gemma 4's drafter's backed context extents no block holds take.
    #[must_use]
    pub(crate) fn layered_drafter_spare_bytes(&self) -> u64 {
        self.layered_drafter()
            .map_or(0, LayeredDrafter::spare_context_bytes)
    }

    /// **Gemma 4's drafter's context extents no block holds, given back** (a room road's give): the bytes they held. The
    /// appends still waiting are queued first, so no extent an append will write is counted spare.
    ///
    /// # Errors
    /// A driver refusal of an append queued.
    pub(crate) fn give_back_layered_drafter_extents(&mut self) -> R<u64> {
        let bytes = self.layered_drafter_spare_bytes();
        if bytes == 0 {
            return Ok(0);
        }
        self.layered_drafter_queue_waiting()?;
        Ok(self.layered_drafter_mut().map_or(0, |drafter| {
            let before = drafter.spare_context_bytes();
            drafter.give_back_spare_extents();
            before.saturating_sub(drafter.spare_context_bytes())
        }))
    }

    /// **Takes Gemma 4's drafter away**: its captures leave the pass, so the recorded graphs (which name its buffers) go.
    pub(crate) fn detach_layered_drafter(&mut self) {
        self.give_up_cut();
        if self
            .program
            .drafter_slot_mut()
            .and_then(Option::take)
            .is_some()
        {
            self.graph_set.clear();
        }
    }

    /// The program's drafter, where one is attached.
    pub(crate) fn layered_drafter(&self) -> Option<&LayeredDrafter> {
        self.program.drafter_slot().and_then(Option::as_deref)
    }

    /// The program's drafter, to change.
    pub(crate) fn layered_drafter_mut(&mut self) -> Option<&mut LayeredDrafter> {
        self.program
            .drafter_slot_mut()
            .and_then(Option::as_deref_mut)
    }

    /// **Before a pass of `rows` is queued** (`prompt` a prompt chunk's): where its taps are captured, and every waiting
    /// append queued ahead of a pass that is neither a prompt's nor a narrow one whose seats asked no draft
    /// ([`LayeredDrafter::before_pass`]). Nothing without a drafter.
    ///
    /// # Errors
    /// A driver refusal.
    ///
    /// A prompt pass cut at a layer's end (ABI 80, `segment` its layers) captures every segment's taps into one slot, held
    /// from its first segment to its last ([`LayeredDrafter::before_kept_pass`], [`LayeredDrafter::resume_kept`]).
    pub(crate) fn layered_drafter_before_pass(
        &mut self,
        rows: &[StepRow],
        prompt: bool,
        segment: Option<(usize, usize)>,
    ) -> R<()> {
        let Self {
            program, stream, ..
        } = self;
        let layers = program.drafted_layers();
        let Some(slot) = program.drafter_slot_mut() else {
            return Ok(());
        };
        match (slot.as_deref_mut(), segment) {
            (None, _) => Ok(()),
            (Some(drafter), None) => drafter.before_pass(stream, rows, prompt),
            (Some(drafter), Some((0, to))) => drafter.before_kept_pass(stream, to < layers),
            (Some(drafter), Some((_, to))) => drafter.resume_kept(to < layers),
        }
    }

    /// **Whether a prompt pass may open a cut at a layer's end beside Gemma 4's drafter** (ABI 80): no drafter, or one that
    /// captures the cut pass past its first prompt slot ([`LayeredDrafter::holds_a_kept_slot`]); a pass it cannot runs whole.
    ///
    /// # Errors
    /// A driver refusal of a waiting append queued.
    pub(crate) fn layered_drafter_holds_a_kept_slot(&mut self) -> R<bool> {
        let Self {
            program,
            stream,
            group,
            ..
        } = self;
        match program.drafter_slot_mut().and_then(Option::as_deref_mut) {
            Some(drafter) => drafter.holds_a_kept_slot(stream, || {
                if let Some(rank) = group {
                    rank.pass_started = true;
                }
            }),
            None => Ok(true),
        }
    }

    /// **Queues every append that waits** on the engine's stream: before a draft,
    /// before extents are given back, and in a test before the drafter's context is read.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn layered_drafter_queue_waiting(&mut self) -> R<()> {
        let Self {
            program, stream, ..
        } = self;
        match program.drafter_slot_mut().and_then(Option::as_deref_mut) {
            Some(drafter) => drafter.queue_waiting(stream),
            None => Ok(()),
        }
    }

    /// **The drafter's append of the pass just queued** (`rows`, in its order), queued behind it on the engine's stream (a
    /// prompt pass's launches at the drafter's next use), and the seats' steps noted (`chained` a chained pass). Nothing
    /// without a drafter.
    pub(crate) fn layered_drafter_follow(&mut self, rows: &[StepRow], chained: bool) -> R<()> {
        let Self {
            program,
            row_staging,
            stream,
            ..
        } = self;
        let Some(drafter) = program.drafter_slot_mut().and_then(Option::as_deref_mut) else {
            return Ok(());
        };
        let staging = row_staging
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        drafter.follow(rows, chained, staging, stream)
    }

    /// **One draft** for `seat` at `position` after `anchor`: up to `want` proposals (at most a block less one), the empty
    /// answer for a seat whose context does not stand at `position` or that the pool cannot map. A draft run before the seat
    /// asked answers it where it stands at that position after that anchor; the others are drafted, in passes of at most
    /// [`DRAFT_REQUESTS`], with every seat a verify named.
    ///
    /// # Errors
    /// No drafter, or a driver refusal.
    pub(crate) fn layered_draft(
        &mut self,
        seat: usize,
        position: usize,
        anchor: u32,
        want: usize,
    ) -> R<Vec<u32>> {
        let want = want.clamp(1, DRAFT_BLOCK - 1);
        let requests = [(seat, position, anchor)];
        let mut plan = self.layered_draft_plan(&requests, want)?;
        let drafting = std::mem::take(&mut plan.drafting);
        for pass in drafting.chunks(self.layered_draft_pass_requests()) {
            let picked = self.layered_draft_pass(pass, want)?;
            self.layered_drafted(&requests, pass, picked, &mut plan.answers)?;
        }
        Ok(plan.answers.into_iter().next().unwrap_or_default())
    }

    /// **The plan of a draft** of `want` proposals for `requests` (`(seat, position, anchor)`): the prompt passes' appends
    /// queued first (the draft reads their contexts), the extents a draft's blocks may take backed, then the shared plan
    /// (`DraftContexts::plan_draft`): the answers already drafted and the seats to draft now.
    ///
    /// # Errors
    /// No drafter, or a driver refusal.
    pub(crate) fn layered_draft_plan(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
    ) -> R<draft_contexts::DraftPlan> {
        self.layered_drafter_queue_waiting()?;
        let drafter = self
            .layered_drafter_mut()
            .ok_or_else(|| refused("no drafter is attached to this program"))?;
        Ok(drafter.plan(requests, want))
    }

    /// **The draw `seat` drafts under from now on** (ABI 46), of a drafter that selects its paths; any other proposes its
    /// greedy tokens whatever the draw.
    pub(crate) fn layered_draft_under(
        &mut self,
        seat: usize,
        draw: Option<(usize, SamplingParamsRepr)>,
    ) {
        if let Some(drafter) = self.layered_drafter_mut()
            && drafter.shape.selector.is_some()
        {
            drafter.drawn.set(seat, draw);
        }
    }

    /// **`tokens` as the records of `draft_sampled`** ([`DrawnDrafts::answer`]).
    pub(crate) fn layered_drawn(
        &self,
        walk: (usize, usize, u32),
        tokens: &[u32],
        out: &mut [DraftProposalRepr],
    ) -> usize {
        match self.layered_drafter() {
            Some(drafter) => drafter.drawn.answer(walk, tokens, out),
            None => 0,
        }
    }

    /// The requests one draft pass carries at most ([`draft_pass_requests`] of the engine's pass rows).
    pub(crate) fn layered_draft_pass_requests(&self) -> usize {
        draft_pass_requests(self.limits.max_rows)
    }

    /// **The proposals one pass picked**, noted in the shared bookkeeping (`DraftContexts::drafted`) and the asking
    /// requests' `answers` written.
    ///
    /// # Errors
    /// No drafter.
    pub(crate) fn layered_drafted(
        &mut self,
        requests: &[(usize, usize, u32)],
        pass: &[(usize, usize, u32)],
        picked: Vec<Vec<u32>>,
        answers: &mut [Vec<u32>],
    ) -> R<()> {
        self.layered_drafter_mut()
            .ok_or_else(|| refused("the drafter left its program"))?
            .contexts
            .drafted(requests, pass, picked, answers);
        Ok(())
    }

    /// **One draft pass** over `drafting` (`(seat, position, anchor)`, each seat's context standing at its position and its
    /// block mapped): `want` proposals each, in order. On a tensor group's rank the pass is the rank's share: each layer's
    /// output and down products are partial sums, added over the ranks at the group's exchange before their residual add
    /// (vLLM's row-parallel products), so every rank holds the same proposal rows; rank zero runs the head and the pick
    /// and answers the proposals, every other rank answers none, once its card has passed the pass and its exchange stood
    /// whole.
    pub(crate) fn layered_draft_pass(
        &mut self,
        drafting: &[(usize, usize, u32)],
        want: usize,
    ) -> R<Vec<Vec<u32>>> {
        if matches!(self.program, super::DenseProgram::MuseGlimmer(_)) {
            return self.muse_glimmer_draft_pass(drafting, want);
        }
        let Self {
            program,
            stream,
            group,
            ..
        } = self;
        let group: Option<&super::DenseRank> = group.as_ref();
        let super::DenseProgram::Gemma4(gemma) = program else {
            return Err(refused("no Gemma 4 program"));
        };
        let gemma: &mut Gemma4Part = gemma;
        let Some(drafter) = gemma.drafter.as_deref_mut() else {
            return Err(refused("no drafter is attached to this Gemma 4 program"));
        };
        let stream: &Stream = stream;
        let launch = drafter.prepare_draft(drafting)?;
        // the rest of the pass reads the program (its word table's gather and head) beside the drafter
        let gemma: &Gemma4Part = gemma;
        let drafter = gemma
            .drafter
            .as_deref()
            .ok_or_else(|| refused("the drafter left its program"))?;
        let shape = &drafter.shape;
        let requests = drafting.len();
        let rows32 = launch.rows();
        let w = &drafter.work;
        // the block's raw word rows, through Gemma's gather of the word table the release holds, with no scale
        let vocabulary = gemma.shape.vocabulary;
        gemma.word_rows(&w.ids, &w.hidden, rows32, stream)?;
        drafter.queue_dense_layers(stream, &launch, group)?;
        // a rank that runs no head answers no proposal, once its card passed the pass and its exchange stood whole
        let Some(head) = &w.head else {
            stream.synchronize().map_err(fail)?;
            if let Some(rank) = group {
                rank.exchange.borrow().check()?;
            }
            return Ok(vec![Vec::new(); requests]);
        };
        // the proposal rows of every block side by side, then the drafter's final norm through Gemma's head norm (its
        // quantised rows for the tied head) and the head over every proposal row, a window of the vocabulary at a time
        // ([`HEAD_WINDOW_WORDS`]), each window's rows picked before the next takes the logits
        drafter.compact(stream, requests, want)?;
        let read = (requests * want) as u32;
        let output_norm = drafter.vector(DFlashVector::OutputNorm, 0)?;
        let greedy = gemma.greedy_pick();
        let rows = rows_view(&w.compact, shape.model_dim as u32 * 4, 0, read)?;
        let window_bytes = read as usize * PICK_RECORD_BYTES;
        let pick = greedy_pick::launch_config(read).ok_or("the drafter's pick launch")?;
        let mut bases = Vec::new();
        gemma.head_rows(
            (Arg::View(&rows), Arg::View(&output_norm), shape.epsilon),
            (&head.logits, head_window(shape, read as usize)),
            read,
            stream,
            |from, words| {
                let picks = view(&head.picks, bases.len() * window_bytes, window_bytes)?;
                bases.push(from);
                // the words a draft never proposes, out of this window's rows before its pick
                if let Some((list, count)) = &drafter.never_proposed {
                    drafter.kernels.mask.launch(
                        [read, 1, 1],
                        [32, 1, 1],
                        0,
                        &[
                            Arg::Ptr(&head.logits),
                            Arg::Ptr(list),
                            Arg::U32(*count),
                            Arg::U32(from),
                            Arg::U32(words),
                        ],
                        Some(stream),
                    )?;
                }
                greedy.launch(
                    pick.grid,
                    pick.block,
                    0,
                    &[Arg::Ptr(&head.logits), Arg::View(&picks), Arg::U32(words)],
                    Some(stream),
                )?;
                Ok(())
            },
        )?;
        stream.synchronize().map_err(fail)?;
        if let Some(rank) = group {
            rank.exchange.borrow().check()?;
        }
        let mut bytes = vec![0_u8; bases.len() * window_bytes];
        view(&head.picks, 0, bytes.len())?
            .read(&mut bytes)
            .map_err(fail)?;
        let parts: Vec<Vec<[u32; 4]>> = bytes
            .chunks(window_bytes.max(1))
            .map(|window| {
                window
                    .as_chunks::<PICK_RECORD_BYTES>()
                    .0
                    .iter()
                    .map(|record| {
                        let word = |at: usize| {
                            u32::from_le_bytes([
                                record[at],
                                record[at + 1],
                                record[at + 2],
                                record[at + 3],
                            ])
                        };
                        [word(0), word(4), word(8), word(12)]
                    })
                    .collect()
            })
            .collect();
        // the windows' picks joined in order: the whole row's pick, bit for bit
        let picked: Vec<u32> = greedy_pick::join_picks(&parts, &bases, read as usize)
            .into_iter()
            .map(proposed_word)
            .collect();
        // a row with no number above negative infinity picks no token: the draft ends before it
        let answers: Vec<Vec<u32>> = (0..requests)
            .map(|slot| {
                picked
                    .get(slot * want..(slot + 1) * want)
                    .unwrap_or_default()
                    .iter()
                    .copied()
                    .take_while(|token| *token < vocabulary)
                    .collect()
            })
            .collect();
        if crate::diagnostics::drafter_trace_on() {
            for (&(seat, position, anchor), proposals) in drafting.iter().zip(&answers) {
                eprintln!(
                    "tenta drafter_draft seat={seat} position={position} anchor={anchor} want={want} proposals={proposals:?}"
                );
            }
        }
        Ok(answers)
    }

    /// **One draft pass of Muse Glimmer's drafter** over `drafting` (`(seat, position, anchor)`, each seat's context
    /// standing at its position): `want` proposals each, the selector's paths (ADR-0016 amendment of 2026-12-19, Meta's
    /// DFlash 2 drafter). The block's rows are the program's raw word rows (`transformers`' note: the drafter embeds
    /// without the norm), gathered from the `Q4_K` word table on the card; the drafter's layers; the proposal rows normed
    /// by the drafter's output norm, quantised to per-token INT8 and read by the program's untied head on the token tile,
    /// the raw head `W · h` before the model's `logit_scale` and any cap (`MuseGlimmerPart::draft_head`); then the
    /// selector over them and the walk of its paths. Waited for.
    ///
    /// # Errors
    /// No drafter, or a driver refusal.
    fn muse_glimmer_draft_pass(
        &mut self,
        drafting: &[(usize, usize, u32)],
        want: usize,
    ) -> R<Vec<Vec<u32>>> {
        let Self {
            program,
            stream,
            group,
            ..
        } = self;
        let group: Option<&super::DenseRank> = group.as_ref();
        let super::DenseProgram::MuseGlimmer(muse) = program else {
            return Err(refused("no Muse Glimmer program"));
        };
        let muse: &mut MuseGlimmerPart = muse;
        let Some(drafter) = muse.drafter.as_deref_mut() else {
            return Err(refused(
                "no drafter is attached to this Muse Glimmer program",
            ));
        };
        let stream: &Stream = stream;
        let launch = drafter.prepare_draft(drafting)?;
        // the rest of the pass reads the program (its word table's gather and its head) beside the drafter
        let muse: &MuseGlimmerPart = muse;
        let drafter = muse
            .drafter
            .as_deref()
            .ok_or_else(|| refused("the drafter left its program"))?;
        let (hidden, vocabulary) = (muse.dense_shape().hidden, muse.dense_shape().vocabulary);
        let w = &drafter.work;
        muse.draft_word_rows(&w.ids, &w.hidden, launch.rows(), stream)?;
        drafter.queue_dense_layers(stream, &launch, group)?;
        if w.head.is_none() {
            stream.synchronize().map_err(fail)?;
            if let Some(rank) = group {
                rank.exchange.borrow().check()?;
            }
            // (the ranks plan alike, so each keeps the draw its seats were walked under)
            if let Some(drafter) = self.layered_drafter_mut() {
                for &walk in drafting {
                    drafter.drawn.walked(walk, None);
                }
            }
            return Ok(vec![Vec::new(); drafting.len()]);
        }
        drafter.compact(stream, drafting.len(), want)?;
        let read = (drafting.len() * want) as u32;
        let normed = drafter.norm_proposals(stream, read)?;
        let codes = drafter.quantize(stream, Arg::Ptr(normed), hidden, read)?;
        let logits = drafter.logits()?;
        muse.draft_head(codes, logits, read, stream)?;
        drafter.queue_selector(stream, (normed, logits), read, vocabulary)?;
        stream.synchronize().map_err(fail)?;
        if let Some(rank) = group {
            rank.exchange.borrow().check()?;
        }
        let anchors: Vec<u32> = drafting.iter().map(|&(_, _, anchor)| anchor).collect();
        let draws: Vec<_> = drafting
            .iter()
            .map(|&(seat, position, _)| drafter.drawn.at(seat, position))
            .collect();
        let (answers, records) = drafter.walk(&anchors, &draws, want)?;
        if crate::diagnostics::drafter_trace_on() {
            for (&(seat, position, anchor), proposals) in drafting.iter().zip(&answers) {
                eprintln!(
                    "tenta drafter_draft seat={seat} position={position} anchor={anchor} want={want} proposals={proposals:?}"
                );
            }
        }
        if let Some(drafter) = self.layered_drafter_mut() {
            for (&walk, records) in drafting.iter().zip(records) {
                drafter.drawn.walked(walk, records);
            }
        }
        Ok(answers)
    }
}

/// **The word a draft row's joined pick proposes** (`greedy_pick::join_picks`' record): its token, or none (`u32::MAX`)
/// where the row held no logit above negative infinity. Such a row's pick names the first word at negative infinity, which
/// is a word the mask wrote there (`dflash_mask_words_f32`) where every other logit is `NaN` or negative infinity: the
/// drafter would propose a word it never proposes (Astra on AMD's mask, 2026-12-17). The seat's draft ends before it.
fn proposed_word([token, candidates, ..]: [u32; 4]) -> u32 {
    if candidates == 0 { u32::MAX } else { token }
}

/// **`nvidia-drafter-trace`'s tap line** (diagnostic): the pass's `words` `f32` values of target layer `ordinal`'s
/// residual read back once the stream reaches them, their largest magnitude and how many lie past half precision's
/// largest value or are not numbers.
fn trace_taps(stream: &Stream, x: &DeviceBuffer, ordinal: usize, rows: u32, words: u32) -> R<()> {
    stream.synchronize().map_err(fail)?;
    let mut bytes = vec![0_u8; words as usize * 4];
    view(x, 0, bytes.len())?.read(&mut bytes).map_err(fail)?;
    let (mut largest, mut past, mut nan) = (0_f32, 0_usize, 0_usize);
    for value in bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
    {
        if value.is_nan() {
            nan += 1;
        } else {
            largest = largest.max(value.abs());
            if value.abs() > 65_504.0 {
                past += 1;
            }
        }
    }
    eprintln!(
        "tenta drafter_taps layer={ordinal} rows={rows} max_abs={largest} past_half={past} nan={nan}"
    );
    Ok(())
}

#[cfg(test)]
fn test_drafter_shape(model_dim: usize, vocabulary: u32) -> DFlashShape {
    DFlashShape {
        never_proposed: Vec::new(),
        model_dim,
        hidden_dim: 4_096,
        block_size: DRAFT_BLOCK,
        mask_token: 4,
        target_layers: vec![1, 12, 23, 35, 46, 57],
        layers: 5,
        heads: 64,
        kv_heads: 8,
        head_dim: 128,
        rope_base: 1_000_000.0,
        epsilon: 1e-6,
        conv_group: 0,
        radius: 0,
        vocabulary,
        selector: None,
        windows: vec![Some(2_047), Some(2_047), Some(2_047), Some(2_047), None],
    }
}

/// **A drafter image of Gemma 4 31B's DFlash geometry over a target of `model_dim` and `vocabulary`** (a test's): every
/// matrix's `Q8_0` steps with block scales of 1/128 and pseudo-random codes, every vector's elements one.
#[cfg(test)]
pub(crate) fn test_drafter(model_dim: usize, vocabulary: u32) -> (DFlashShape, Vec<u8>) {
    use tenta_execution_artifact::DFLASH_Q8_STEP_BYTES;
    let shape = test_drafter_shape(model_dim, vocabulary);
    let layout = DFlashLayout::of(&shape).expect("the geometry's layout");
    let mut image = vec![0_u8; layout.device_bytes()];
    let scale = tenta_quant::f32_to_fp16(1.0 / 128.0).to_le_bytes();
    for (n, (_, _, placed)) in layout.matrices().iter().enumerate() {
        let bytes = &mut image[placed.offset..placed.offset + placed.bytes()];
        for (s, step) in bytes
            .as_chunks_mut::<DFLASH_Q8_STEP_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            for half in step[..16].as_chunks_mut::<2>().0 {
                half.copy_from_slice(&scale);
            }
            for (c, code) in step[16..].iter_mut().enumerate() {
                let x = (n as u64 + 1)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(((s * 256 + c) as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                *code = ((x ^ (x >> 29)) >> 7) as u8;
            }
        }
    }
    for (_, _, placed) in layout.vectors() {
        for element in image[placed.offset..placed.offset + placed.elements * 4]
            .as_chunks_mut::<4>()
            .0
        {
            element.copy_from_slice(&1.0_f32.to_le_bytes());
        }
    }
    (shape, image)
}

/// **The requests one draft pass carries at most**: [`DRAFT_REQUESTS`], as many whole blocks of [`DRAFT_BLOCK`] rows as a
/// pass of `max_rows` holds (a pass's rows past `max_rows` are refused by the exchange), at least one.
fn draft_pass_requests(max_rows: usize) -> usize {
    DRAFT_REQUESTS.min(max_rows / DRAFT_BLOCK).max(1)
}

/// **`seat`'s two records of a draft pass at `position`** ([`dk::DFLASH_PAGED_RECORD_WORDS`] words each: the table row's first
/// entry, the block's position, the first position read, a word unused): the full layers' through its table row from its
/// context's first position, the sliding layers' through its ring row from the ring's (`DraftContexts::table_base`, `DraftContexts::window_base`), so a
/// context started behind text the drafter never read is drafted over from its own first rows.
fn seat_records(
    contexts: &DraftContexts,
    seat: usize,
    position: usize,
    (table_at, ring_at): (usize, usize),
) -> [[u32; dk::DFLASH_PAGED_RECORD_WORDS as usize]; RECORD_GROUPS] {
    [
        (table_at, contexts.table_base(seat)),
        (ring_at, contexts.window_base(seat)),
    ]
    .map(|(row, from)| [row as u32, position as u32, from as u32, 0])
}

/// **A draft's plan with the seats the host's gate let go left out** (ABI 86's `let_go_drafting`, the review of 736e5e318):
/// a let-go seat's ask is answered empty and never reaches the shared plan (`DraftContexts::plan_draft`), so it is not
/// noted asking, fed again or answered from a draft kept for it, and no let-go seat is drafted beside another seat's ask or
/// ahead of its own (its context may still stand where a copy in flight pins it). Every other ask is the shared plan's,
/// answered in `requests`' order.
pub(crate) fn plan_leaving_out(
    contexts: &mut DraftContexts,
    let_go: &std::collections::HashSet<usize>,
    requests: &[(usize, usize, u32)],
    want: usize,
    write: &mut draft_contexts::RowWrite<'_>,
) -> draft_contexts::DraftPlan {
    if let_go.is_empty() {
        return contexts.plan_draft(requests, want, write);
    }
    let asked: Vec<(usize, usize, u32)> = requests
        .iter()
        .copied()
        .filter(|(seat, ..)| !let_go.contains(seat))
        .collect();
    let plan = contexts.plan_draft(&asked, want, write);
    let mut answered = plan.answers.into_iter();
    let answers = requests
        .iter()
        .map(|(seat, ..)| {
            if let_go.contains(seat) {
                Vec::new()
            } else {
                answered.next().unwrap_or_default()
            }
        })
        .collect();
    let mut drafting = plan.drafting;
    drafting.retain(|(seat, ..)| !let_go.contains(seat));
    draft_contexts::DraftPlan { answers, drafting }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::Driver;
    use crate::emitter::kernels::{q8_gemm, q8_gemm_f16};

    #[test]
    fn context_reservations_follow_the_served_window_and_price_every_slack_entry() {
        let gemma = test_drafter_shape(512, 4096);
        let muse = muse_drafter_shape();
        for (shape, products) in [
            (&gemma, DrafterProducts::Q8),
            (&muse, DrafterProducts::muse_glimmer(DFlashEncoding::Q4K)),
        ] {
            let (layered, _) = layered_shape(shape);
            let kv = layered.kv_width();
            for (seats, window) in [
                (1, 17),
                (1, 65_536),
                (1, 131_040),
                (1, 131_072),
                (128, 262_144),
            ] {
                let rings = ring_count(&layered, seats);
                let mut c = DraftContexts::new(seats, window, kv).unwrap();
                c.ring_windows(rings);
                c.reads_from_base(1);
                prepare_context_backing(&mut c, false).unwrap();
                let fixed = c.arena_bytes(kv);
                let table = c.table_bytes();
                let entries = draft_contexts::geometry_blocks(window, 1)
                    + tenta_cache::capacity::BlockTable::SLACK_ENTRIES;
                assert_eq!(table.len(), (seats + rings) * entries * 4);
                assert_eq!(
                    c.pool_blocks(),
                    draft_contexts::geometry_blocks(window, seats).min(4096)
                );
                for budgeted in [false, true] {
                    let sizes = drafter_allocations(
                        shape,
                        products,
                        (seats, 256, window),
                        (0, 1),
                        budgeted,
                    )
                    .unwrap();
                    assert_eq!(sizes[sizes.len() - 2], table.len() as u64);
                    if !budgeted {
                        for (layer, slide) in layered.windows.iter().enumerate() {
                            let arena =
                                arena_reserved(&layered, fixed, slide.is_some().then_some(rings))
                                    as u64;
                            assert_eq!(&sizes[2 * layer..2 * layer + 2], &[arena, arena]);
                        }
                    }
                }
                prepare_context_backing(&mut c, true).unwrap();
                assert_eq!(c.backed_extents(), 0);
                assert_eq!(context_reservation(seats, window, kv), c.arena_bytes(kv));
                assert_eq!(c.table_bytes(), table);
                if seats == 128 {
                    assert_eq!(c.pool_blocks(), draft_contexts::DRAFT_POOL_MOST_BLOCKS);
                }
            }
        }
    }

    #[test]
    fn sliding_only_layers_still_need_a_full_logical_row_past_the_fixed_pool() {
        for budgeted in [false, true] {
            for n in [65_504, 65_505, 65_520, 65_521, 130_816, 260_000] {
                let mut c = DraftContexts::new(1, 262_144, 256).unwrap();
                c.ring_windows(1);
                c.reads_from_base(1);
                prepare_context_backing(&mut c, budgeted).unwrap();
                c.grow_to(c.pool_extents()).unwrap();
                c.ring_backed(&(0..c.ring_pool_extents()).collect::<Vec<_>>());
                let mut write = |_: usize, _: &[u8]| Ok(());
                for first in (0..n).step_by(2048) {
                    let rows = 2048.min(n - first);
                    let runs = c.plan_append(&[(0, first, rows, 0)], &mut write);
                    if runs.is_empty() {
                        break;
                    }
                    assert_eq!(runs[0].window_skip, 0);
                    c.appended(&runs);
                }
                assert_eq!(c.held(0) == Some(n), budgeted || n <= 65_520);
                assert_eq!(c.can_draft(0, n, &mut write), budgeted || n <= 65_504);
            }
        }
    }

    #[test]
    fn two_long_prompts_share_the_table_without_growing_the_ring_arenas() {
        let shape = layered_shape(&muse_drafter_shape()).0;
        for ranks in [2, 4] {
            let share = crate::engine::DrafterShare::of(&shape, 0, ranks).unwrap();
            let rank = share.shape();
            assert!(rank.every_layer_slides());
            let mut c = DraftContexts::new(2, 262_144, rank.kv_width()).unwrap();
            c.ring_windows(ring_count(rank, 2));
            c.reads_from_base(1);
            let table = c.table_bytes();
            let rings = c.ring_pool_extents();
            c.size_by_need().unwrap();
            assert_eq!(c.table_bytes(), table);
            assert_eq!(c.pool_extents(), 0);
            assert_eq!(c.ring_pool_extents(), rings);
            c.ring_backed(&(0..rings).collect::<Vec<_>>());
            let mut write = |_: usize, _: &[u8]| Ok(());
            let mut first = 0;
            for end in [65_504, 65_505, 65_521, 131_072, 260_000] {
                while first < end {
                    let rows = (end - first).min(2_048);
                    let runs =
                        c.plan_append(&[(0, first, rows, 0), (1, first, rows, rows)], &mut write);
                    assert_eq!(runs.len(), 2);
                    assert!(runs.iter().all(|run| run.window_skip == 0));
                    c.appended(&runs);
                    first += rows;
                }
                for seat in 0..2 {
                    assert_eq!(c.held(seat), Some(end));
                    assert!(c.can_draft(seat, end, &mut write));
                }
                assert_ne!(c.window_row(0).unwrap(), c.window_row(1).unwrap());
            }
            let held = c.table_bytes();
            assert!(c.size_by_need().is_err());
            assert_eq!(c.table_bytes(), held);
            assert_eq!(c.ring_backed_extents(), rings);
            c.release(0);
            assert!(c.can_draft(1, first, &mut write));
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn only_a_complete_set_of_ring_arenas_can_use_a_long_unbudgeted_table() {
        let _turn = ONE_CARD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let card = Driver::load().unwrap().open(0).unwrap();
        let (mut shape, image) = test_drafter(512, 4096);
        shape.windows.fill(Some(2_047));
        let geometry = (2, 256, 262_144);
        for ranks in [2, 4] {
            let mut d = LayeredDrafter::new(
                &card,
                &shape,
                (&image, DrafterProducts::Q8),
                geometry,
                (0, ranks),
            )
            .unwrap();
            assert_eq!(d.contexts.pool_blocks(), 4096);
            let flags = std::mem::take(&mut d.windowed);
            assert!(!d.table_is_logical());
            d.windowed.extend_from_slice(&flags[1..]);
            assert!(!d.table_is_logical());
            d.windowed = flags;
            assert!(d.table_is_logical());
            assert_eq!(d.slots(false), 0);
            assert_eq!(d.group(true).len(), 2 * shape.layers);
            let table = d.contexts.table_bytes();
            let rings = d.contexts.ring_pool_extents();
            let mapped = |d: &LayeredDrafter| {
                d.arenas
                    .iter()
                    .map(GrowableBuffer::mapped_bytes)
                    .sum::<usize>()
            };
            let granule = card.growable_granule().unwrap();
            let arena = (rings * d.extent_bytes).div_ceil(granule) * granule;
            let charge = arena * 2 * shape.layers;
            d.draw_contexts_on(&card, None).unwrap();
            assert_eq!(
                d.contexts.pool_blocks(),
                draft_contexts::geometry_blocks(geometry.2, 2)
            );
            assert_eq!(d.contexts.table_bytes(), table);
            assert_eq!(d.contexts.ring_backed_extents(), rings);
            assert_eq!(mapped(&d), charge);
            assert_eq!(d.record_bytes_wanted(&[260_000; 2]), 0);
            d.contexts.start_at(0, 65_505);
            assert!(d.draw_contexts_on(&card, None).is_err());
            assert_eq!(d.contexts.held(0), Some(65_505));
            assert_eq!(mapped(&d), charge);
            assert!(d.slot_mapped(1));
        }
    }

    #[test]
    fn a_short_pool_or_a_refused_rebind_preserves_other_held_rows() {
        let mut c = DraftContexts::new(2, 131_072, 256).unwrap();
        c.ring_windows(2);
        c.reads_from_base(1);
        prepare_context_backing(&mut c, true).unwrap();
        c.grow_to(1).unwrap();
        c.ring_backed(&(0..c.ring_pool_extents()).collect::<Vec<_>>());
        let mut write = |_: usize, _: &[u8]| Ok(());
        let runs = c.plan_append(&[(0, 0, 32, 0)], &mut write);
        c.appended(&runs);
        assert!(c.plan_append(&[(1, 0, 1024, 0)], &mut write).is_empty());
        assert_eq!(c.held(1), None);
        let table = c.table_bytes();
        assert!(prepare_context_backing(&mut c, true).is_err());
        assert_eq!(c.table_bytes(), table);
        assert_eq!(c.backed_extents(), 1);
        assert_eq!(c.held(0), Some(32));
        assert!(c.can_draft(0, 32, &mut write));
        let _ = c.publish(0, 42, 32);
        c.release(0);
        c.forget_window(42);
        assert!(prepare_context_backing(&mut c, true).is_err());
        assert_eq!(c.backed_extents(), 1);
        c.drop_prefix(42);
        assert!(prepare_context_backing(&mut c, false).is_err());
        prepare_context_backing(&mut c, true).unwrap();
        assert_eq!(c.backed_extents(), 0);
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_late_ledger_maps_the_guard_with_the_last_context_extent_or_neither() {
        let _turn = ONE_CARD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let card = Driver::load().unwrap().open(0).unwrap();
        let (shape, image) = test_drafter(512, 4096);
        let granule = card.growable_granule().unwrap();
        let budget = 1_u64 << 30;
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let account = Arc::new(ledger.account(budget, granule as u64).unwrap());
        // Exactly 128 full extents plus the guard's own extent.
        let mut d = LayeredDrafter::new(
            &card,
            &shape,
            (&image, DrafterProducts::Q8),
            (1, 256, 131_040),
            (0, 1),
        )
        .unwrap();
        assert!(!d.table_is_logical());
        assert_eq!(d.slots(false), 129);
        assert!(d.arenas.iter().all(|a| a.mapped_bytes() == 0));
        d.draw_contexts_on(&card, None).unwrap();
        assert_eq!(d.contexts.pool_blocks(), 4096);
        d.contexts.start_at(0, 7);
        assert!(d.draw_contexts_on(&card, Some(&account)).is_err());
        assert_eq!(d.contexts.held(0), Some(7));
        assert!(d.slot_mapped(1));
        for index in d.group(false) {
            assert_eq!(d.arenas[index].mapped_bytes(), 65 * d.extent_bytes);
        }
        d.contexts.release(0);
        d.draw_contexts_on(&card, Some(&account)).unwrap();
        assert_eq!(d.contexts.pool_blocks(), 8192);
        assert!(d.slot_mapped(0));
        assert!(!d.slot_mapped(1));
        assert!(d.arenas.iter().all(|a| a.mapped_bytes() == 0));
        assert_eq!(account.device_mapped(), 0);
        let promised = [131_040];
        let full = d.extent_charge(false);
        let wanted = 129 * full + 3 * d.extent_charge(true);
        assert_eq!(d.record_bytes_wanted(&promised), wanted);
        // Leave room for the last ordinary extent but not its guard.
        let hold = account.request(budget - 128 * full).unwrap();
        d.back_blocks(8192, 0);
        assert_eq!(d.contexts.backed_extents(), 127);
        assert_eq!(account.device_mapped(), 127 * full);
        account.cancelled(hold);
        assert!(d.back_promised(&promised));
        assert_eq!(d.contexts.backed_extents(), 128);
        assert_eq!(account.device_mapped(), wanted);
        assert_eq!(d.record_bytes_wanted(&promised), 0);
        assert_eq!(d.spare_context_bytes(), wanted);
        d.give_back_spare_extents();
        assert_eq!(account.device_mapped(), 0);
        assert_eq!(d.record_bytes_wanted(&promised), wanted);
    }

    /// A target's KV mappings survive a replaced or discarded drafter. An
    /// uncharged slot must never grant room against those surviving maps.
    #[test]
    #[ignore = "opens card 0 and reads Muse Glimmer DFlash2 Q4_K"]
    fn dropping_a_drafter_preserves_the_targets_pool_grants() {
        use tenta_serving::dflash::{CATALOGUE, drafter_by_id, load_pinned, pinned_projections};
        let _turn = ONE_CARD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let card = Driver::load().unwrap().open(0).unwrap();
        let id = "meta-muse-glimmer-1.5-30b-dflash2-int4-q4k";
        let entry = drafter_by_id(CATALOGUE, id).unwrap();
        let directory = tenta_test_models::path(&format!("drafters/{id}"));
        let image = load_pinned(entry, std::path::Path::new(directory), 4).unwrap();
        let granule = card.growable_granule().unwrap();
        let budget = 1_u64 << 30;
        let sentinel = 128 * granule;
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let account = Arc::new(ledger.account(budget, granule as u64).unwrap());
        let mut kv = card.reserve_growable(sentinel, granule).unwrap();
        kv.attach_account(account.clone()).unwrap();
        kv.map(0, sentinel).unwrap();
        let build = || {
            let mut d = LayeredDrafter::new(
                &card,
                &image.shape,
                (
                    &image.bytes,
                    DrafterProducts::muse_glimmer(pinned_projections(entry)),
                ),
                (2, 256, 4096),
                (0, 1),
            )
            .unwrap();
            d.draw_contexts_on(&card, Some(&account)).unwrap();
            assert!(d.slot_mapped(0));
            d
        };
        let mut failures = Vec::new();
        let mut check = |phase: &'static str, extra: usize| {
            assert_eq!(kv.mapped_bytes(), sentinel);
            let held = account.device_mapped();
            let free = account.free();
            let expected = (sentinel + extra) as u64;
            let fit = |bytes| match account.request(bytes) {
                Ok(grant) => {
                    account.cancelled(grant);
                    true
                }
                Err(_) => false,
            };
            let fits = fit(budget - expected);
            let over = fit(budget - expected + granule as u64);
            eprintln!(
                "{phase} sentinel={sentinel} extra={extra} held={held} expected={expected} free={free} fits={fits} over={over}"
            );
            if held != expected || free != budget - expected || !fits || over {
                failures.push(phase);
            }
        };
        check("initial", 0);
        let mut d = build();
        let stride = d.slot_stride;
        check("fixed-only", 0);
        drop(d);
        check("detached", 0);
        d = build();
        check("reattached", 0);
        assert!(d.map_slot(1) && d.map_slot(2));
        check("deferred", 2 * stride);
        assert_eq!(d.slot_region.unmap(stride, stride).unwrap(), stride);
        check("partial", stride);
        let mut live = Some(d);
        let prepared = build();
        assert!(
            replace_whole(
                Err(refused("injected replacement refusal")),
                || panic!("invalidated"),
                &mut live
            )
            .is_err()
        );
        drop(prepared);
        assert!(live.as_ref().unwrap().slot_mapped(2));
        check("rejected", stride);
        replace_whole(Ok(build()), || {}, &mut live).unwrap();
        check("replaced", 0);
        let current = live.as_mut().unwrap();
        assert!(current.map_slot(1));
        check("new-deferred", stride);
        drop(live);
        check("final", 0);
        assert!(failures.is_empty(), "{failures:?}");
    }

    #[test]
    fn only_backed_drafter_maps_on_the_active_pool_count() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let pool = Arc::new(ledger.account(4096, 16).unwrap());
        let next = Arc::new(ledger.account(4096, 16).unwrap());
        let held = |mapped, fixed| on_pool(&pool, Some(&pool), mapped, fixed);
        assert_eq!(on_pool(&pool, None, 512, 0), 0);
        assert_eq!(on_pool(&next, Some(&pool), 512, 0), 0);
        assert_eq!(held(0, 0) + held(64, 64), 0);
        assert_eq!(held(512, 0) + held(192, 64), 640);
        assert_eq!(held(256, 0) + held(128, 64), 320);
        assert_eq!(held(0, 0) + held(0, 64), 0);
    }

    /// **A drafter is replaced whole or not at all** (the review of 4c2748e3a, its H1, [`replace_whole`]): a refused build
    /// leaves the old drafter in its slot, alive, and the recorded graphs unrecorded-over (they still name its live
    /// buffers); a build that succeeds drops the graphs first, then the old drafter, and stands in the slot.
    ///
    /// **Mutation caught:** the old drafter dropped before the build (a refusal then leaves the graphs naming freed
    /// buffers and the slot empty under the host's restored link), or the graphs dropped after the old drafter.
    #[test]
    fn a_drafter_is_replaced_whole_or_not_at_all() {
        use std::cell::RefCell;
        use std::rc::Rc;
        struct Drafter(&'static str, Rc<RefCell<Vec<String>>>);
        impl Drop for Drafter {
            fn drop(&mut self) {
                self.1.borrow_mut().push(format!("dropped {}", self.0));
            }
        }
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut slot = Some(Drafter("a", Rc::clone(&events)));
        let refused_build: R<Drafter> = Err(refused("an allocation refused"));
        assert!(
            replace_whole(
                refused_build,
                || events.borrow_mut().push("graphs".into()),
                &mut slot
            )
            .is_err()
        );
        assert_eq!(slot.as_ref().map(|drafter| drafter.0), Some("a"));
        assert!(events.borrow().is_empty(), "{:?}", events.borrow());
        let built = Ok(Drafter("b", Rc::clone(&events)));
        assert!(
            replace_whole(
                built,
                || events.borrow_mut().push("graphs".into()),
                &mut slot
            )
            .is_ok()
        );
        assert_eq!(slot.as_ref().map(|drafter| drafter.0), Some("b"));
        assert_eq!(*events.borrow(), ["graphs", "dropped a"]);
    }

    /// **A replacement is admitted against the room beside the old drafter, a first attach is not asked** (the review of
    /// 4c2748e3a, its H1, the coordinator's ruling of 2026-12-19): a replacement whose new drafter takes more than the room
    /// is refused by name; one that fits, and a first attach whatever its bytes, go on. The room is the card's free memory
    /// and the budget's admission, the smaller.
    ///
    /// **Mutation caught:** a replacement admitted past the room, or a first attach asked (the host already priced it).
    #[test]
    fn a_replacement_is_refused_by_name_where_both_drafters_do_not_fit() {
        let muse = muse_drafter_shape();
        let new_bytes = drafter_device_bytes(
            &muse,
            DrafterProducts::muse_glimmer(DFlashEncoding::Q4K),
            (8, 512, 32_768),
            (0, 1),
            false,
            true,
        )
        .expect("one card");
        assert!(replacement_fits(true, new_bytes, new_bytes).is_ok());
        assert!(replacement_fits(false, new_bytes, 0).is_ok());
        let refusal = replacement_fits(true, new_bytes, new_bytes - 1)
            .expect_err("both drafters do not fit")
            .0;
        assert!(
            refusal.starts_with("a drafter replaced while another is attached is built beside it")
                && refusal.contains(&format!("{new_bytes} B")),
            "{refusal}"
        );
    }

    /// **Muse Glimmer's ring is asked what the drafter charges** (the review of 4c2748e3a, its H4): the host's ask
    /// ([`layered_seat_ring_record_bytes`]) is the shared packed rings' figure over the shape the drafter is cut by, and a
    /// whole ring's extents times the drafter's own charge of an extent of every ringed arena (two arenas a layer, each
    /// extent [`context_extent_bytes`], [`LayeredDrafter::record_bytes_wanted`]'s figure): 62,914,560 bytes, where the
    /// hybrid ring it was priced as is 83,886,080; Gemma 4's drafter, which keeps a full layer, answers none.
    ///
    /// **Mutation caught:** the shape priced before its cut, or an extent other than the one the arenas are reserved in.
    #[test]
    fn muse_glimmers_ring_is_asked_what_the_drafter_charges() {
        let shape = muse_drafter_shape();
        let (layered, _) = layered_shape(&shape);
        let charge = (2 * layered.layers * context_extent_bytes(layered.kv_width())) as u64;
        let mut contexts = DraftContexts::new(4, 131_072, layered.kv_width()).unwrap();
        contexts.ring_windows(ring_count(&layered, 4));
        let one_ring = contexts.ring_promised_extents([131_072]) as u64;
        assert_eq!(
            layered_seat_ring_record_bytes(&shape),
            Some(one_ring * charge)
        );
        assert_eq!(layered_seat_ring_record_bytes(&shape), Some(62_914_560));
        assert_eq!(
            crate::engine::dflash_ring_record_bytes(&shape, 2 << 20),
            83_886_080
        );
        let (gemma, _) = test_drafter(5_376, 262_144);
        assert_eq!(layered_seat_ring_record_bytes(&gemma), None);
    }

    /// **A draft's records name where each group of layers begins to read** (2026-12-25): the full layers at their context's
    /// first row, the sliding ones at the ring's where that is later, and a context from zero at zero.
    ///
    /// **Mutation caught:** the sliding layers told the context's base alone (they read the rows another seat left in the
    /// ring), or the full layers told the ring's (they lose the text before it).
    #[test]
    fn a_drafts_records_name_where_each_group_begins() {
        let mut contexts = DraftContexts::new(2, 40_960, 1024).expect("the bookkeeping");
        contexts.ring_windows(2);
        contexts.reads_from_base(1);
        let every: Vec<usize> = (0..contexts.ring_pool_extents()).collect();
        contexts.ring_backed(&every);
        let mut write = |_: usize, _: &[u8]| -> std::io::Result<()> { Ok(()) };
        let runs = contexts.plan_append(&[(0, 0, 40, 0)], &mut write);
        contexts.appended(&runs);
        contexts.start_at(1, 3248);
        let runs = contexts.plan_append(&[(1, 3248, 19, 0)], &mut write);
        contexts.appended(&runs);
        assert_eq!(
            seat_records(&contexts, 0, 40, (5, 900)),
            [[5, 40, 0, 0], [900, 40, 0, 0]]
        );
        assert_eq!(
            seat_records(&contexts, 1, 3267, (6, 901)),
            [[6, 3267, 3248, 0], [901, 3267, 3248, 0]]
        );
        // seat 0's context reads from zero in the table while its ring was written from its row 8 alone
        contexts.release(0);
        let runs = contexts.plan_append(&[(0, 0, 4_000, 0)], &mut write);
        contexts.appended(&runs);
        contexts.keep(0, 1_000);
        let runs = contexts.plan_append(&[(0, 1_000, 20, 0)], &mut write);
        contexts.appended(&runs);
        assert_eq!(
            seat_records(&contexts, 0, 1_020, (5, 900)),
            [[5, 1_020, 0, 0], [900, 1_020, 1_000, 0]]
        );
    }

    /// **A seat the host's gate let go is drafted on no road until its next request** (ABI 86's `let_go_drafting`, the
    /// review of 736e5e318, [`plan_leaving_out`]): seat 1, whose last verify named its next draft and for which a draft was
    /// run ahead and kept, is let go while a copy in flight pins its context, so the shared plan alone could still draft
    /// it. Its own ask is answered empty (not from the kept draft) and drafts nothing; seat 0's ask drafts seat 0 alone,
    /// not seat 1 beside it or ahead; taken in at its next request and run from position zero, seat 1 drafts again and the
    /// last request's kept draft answers nothing.
    ///
    /// **Mutation caught:** a plan that hands the let-go seat's ask to the shared plan (answered `[9, 9, 9]`, drafted), one
    /// that keeps it among the drafted seats (drafted ahead beside seat 0), or a take-in that keeps the mark.
    #[test]
    fn a_seat_let_go_is_drafted_on_no_road_until_its_next_request() {
        let mut contexts = DraftContexts::new(3, 4096, 1024).expect("the bookkeeping");
        let mut write = |_: usize, _: &[u8]| -> std::io::Result<()> { Ok(()) };
        for seat in 0..3 {
            let runs = contexts.plan_append(&[(seat, 0, 23, 0)], &mut write);
            contexts.appended(&runs);
        }
        // seat 1's next draft named by its last verify, and a draft run ahead for it and kept
        contexts.expect(1, Some((23, 7)));
        let mut answers = vec![Vec::new()];
        contexts.drafted(
            &[(0, 23, 5)],
            &[(1, 23, 7)],
            vec![vec![9, 9, 9]],
            &mut answers,
        );
        // let go under a copy in flight: the shared bookkeeping keeps its context
        contexts.pin_seat(1, true);
        assert!(!contexts.let_go_for_good(1), "a pinned context stays");
        assert_eq!(contexts.held(1), Some(23));
        let mut let_go = std::collections::HashSet::from([1]);
        let own = plan_leaving_out(&mut contexts, &let_go, &[(1, 23, 7)], 3, &mut write);
        assert_eq!(
            own.answers,
            vec![Vec::<u32>::new()],
            "its own ask answers nothing"
        );
        assert!(own.drafting.is_empty(), "its own ask drafts nothing");
        let other = plan_leaving_out(&mut contexts, &let_go, &[(0, 23, 5)], 3, &mut write);
        assert!(
            other.drafting.iter().all(|(seat, ..)| *seat != 1),
            "another seat's ask drafts it neither beside nor ahead: {:?}",
            other.drafting
        );
        assert_eq!(
            other.drafting.first().map(|run| run.0),
            Some(0),
            "seat 0 drafts its own"
        );
        // its next request: taken in at its first promise, run from position zero
        contexts.pin_seat(1, false);
        let_go.remove(&1);
        let runs = contexts.plan_append(&[(1, 0, 17, 0)], &mut write);
        contexts.appended(&runs);
        let next = plan_leaving_out(&mut contexts, &let_go, &[(1, 17, 4)], 3, &mut write);
        assert_eq!(
            next.answers,
            vec![Vec::<u32>::new()],
            "the last request's kept draft answers nothing"
        );
        assert_eq!(next.drafting, vec![(1, 17, 4)], "its next request drafts");
    }

    /// **A degenerate draft row proposes nothing** ([`proposed_word`], Astra on AMD's mask, 2026-12-17): the row masked as
    /// `dflash_mask_words_f32` masks it (negative infinity at each listed word unless it holds a `NaN`), picked a window at
    /// a time by the pick rule and joined. Where every unmasked logit is `NaN` or negative infinity the join names a masked
    /// word (word 0, or the first masked word of a later window), and the draft ends there instead; an all-`NaN` row and a
    /// row with a number propose as before, never a masked word.
    #[test]
    fn a_draft_row_with_no_number_proposes_no_masked_word() {
        const WINDOW: usize = 4;
        let propose = |row: &[f32], masked: &[usize]| {
            let row: Vec<f32> = row
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    if masked.contains(&i) && !v.is_nan() {
                        f32::NEG_INFINITY
                    } else {
                        *v
                    }
                })
                .collect();
            let parts: Vec<Vec<[u32; 4]>> = row
                .chunks(WINDOW)
                .map(|window| {
                    let (token, count, bits) = greedy_pick::greedy_pick_reference(window);
                    vec![[token, count, bits, 0]]
                })
                .collect();
            let bases: Vec<u32> = (0..parts.len()).map(|w| (w * WINDOW) as u32).collect();
            let joined = greedy_pick::join_picks(&parts, &bases, 1)[0];
            (joined[0], proposed_word(joined))
        };
        let (nan, ninf) = (f32::NAN, f32::NEG_INFINITY);
        // word 0 masked, every other logit negative infinity or NaN: the join names word 0, the draft proposes nothing
        assert_eq!(
            propose(&[2.0, ninf, ninf, ninf, ninf, ninf, ninf, ninf], &[0]),
            (0, u32::MAX)
        );
        assert_eq!(
            propose(&[2.0, nan, nan, nan, nan, nan, nan, nan], &[0]),
            (0, u32::MAX)
        );
        // the first masked word of a later window
        assert_eq!(
            propose(&[nan, nan, nan, nan, nan, 1.0, nan, nan], &[5]),
            (5, u32::MAX)
        );
        // an all-NaN row (its masked words keep their NaN) names no token either way
        assert_eq!(propose(&[nan; 8], &[0, 5]), (u32::MAX, u32::MAX));
        // a row with a number proposes it, never the masked word that held the largest logit
        assert_eq!(
            propose(&[9.0, ninf, nan, ninf, ninf, 0.5, ninf, nan], &[0]),
            (5, 5)
        );
    }

    /// **A draft's head window is as wide as the logits buffer holds its rows** ([`head_window`]): a lone draft of fifteen
    /// rows reads Gemma 4's vocabulary in four windows of 65,536 words, a full pass of eight drafts at the buffer's
    /// [`HEAD_WINDOW_WORDS`]; every window is aligned, inside the buffer for its rows, and its picks inside the records
    /// [`head_pick_bytes`] prices.
    #[test]
    fn a_drafts_head_window_widens_to_what_its_rows_leave() {
        let vocabulary = 262_144_usize;
        let (shape, _) = test_drafter(256, 262_144);
        let (rows, words) = head_logits(&shape);
        let align = HEAD_WINDOW_ALIGN as usize;
        assert_eq!(head_window(&shape, 15), 65_536);
        assert_eq!(head_window(&shape, rows), HEAD_WINDOW_WORDS);
        for read in 1..=rows {
            let window = head_window(&shape, read) as usize;
            assert!(window >= words && window <= vocabulary, "{read}: {window}");
            assert!(
                window == vocabulary || window.is_multiple_of(align),
                "{read}: {window}"
            );
            assert!(read * window <= rows * words, "{read}: {window}");
            assert!(
                vocabulary.div_ceil(window) * read * PICK_RECORD_BYTES <= head_pick_bytes(&shape),
                "{read}: {window}"
            );
        }
    }

    /// **One resident interleaved `Q8_0` matrix of the image, tile-major** (the encoders' `q8_gemm_f16_tiled` operands, the
    /// reference `q8_step_gemm_f16` answers the bits of): its `rows × columns` codes in the order
    /// `q8_gemm_f16_tiled` reads ([`q8_gemm::q8_tile_major_repack`] of the row-major `s8` codes) and its block scales, `f32`,
    /// `columns / 32` a row. Each code and scale is the image's own, exactly.
    fn tile_major_plane(bytes: &[u8], rows: usize, columns: usize) -> R<(Vec<u8>, Vec<u8>)> {
        use tenta_execution_artifact::{
            DFLASH_Q8_STEP_BYTES, DFLASH_Q8_STEP_COLUMNS, dflash_q8_step_offset,
        };
        let steps = columns / DFLASH_Q8_STEP_COLUMNS;
        if !columns.is_multiple_of(DFLASH_Q8_STEP_COLUMNS)
            || !rows.is_multiple_of(16)
            || bytes.len() < rows * steps * DFLASH_Q8_STEP_BYTES
        {
            return Err(refused("a drafter matrix the tile-major copy does not cut"));
        }
        let mut codes = vec![0_u8; rows * columns];
        let mut scales = Vec::with_capacity(rows * columns / 32 * 4);
        for row in 0..rows {
            for step in 0..steps {
                let at = dflash_q8_step_offset(row, step, steps);
                let block = &bytes[at..at + DFLASH_Q8_STEP_BYTES];
                for half in block[..16].as_chunks::<2>().0 {
                    let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes(*half));
                    scales.extend_from_slice(&scale.to_le_bytes());
                }
                let into = &mut codes[row * columns + step * DFLASH_Q8_STEP_COLUMNS..]
                    [..DFLASH_Q8_STEP_COLUMNS];
                for (code, biased) in into.iter_mut().zip(&block[16..]) {
                    *code = biased ^ 0x80;
                }
            }
        }
        Ok((q8_gemm::q8_tile_major_repack(&codes, rows, columns), scales))
    }

    /// **A pair's ranks are priced their shares of Gemma 4 31B's drafter** (vLLM's layout, `DrafterShare`): 32 query heads
    /// over 4 key heads and 21 of the 42 feed-forward steps a rank, the context projection and the vectors whole, the
    /// head's logits and picks on rank zero alone. Each share is under the whole drafter, rank zero over rank one by the
    /// head's buffers, the two together over the whole by what both hold whole; a group of three does not divide it.
    ///
    /// **A draft pass's rows stay within the engine's pass**: every request carries a whole block of [`DRAFT_BLOCK`] rows,
    /// so a pass of 90 or 120 rows carries five or seven requests (80 or 112 rows), never the 96 or 128 rows a fifteenth
    /// would give.
    ///
    /// **Mutation caught:** the requests bounded by `max_rows / (DRAFT_BLOCK - 1)`.
    #[test]
    fn a_draft_pass_carries_no_more_rows_than_the_pass_holds() {
        for (max_rows, requests) in [(90, 5), (120, 7), (128, 8), (256, 8), (16, 1), (31, 1)] {
            assert_eq!(draft_pass_requests(max_rows), requests, "{max_rows} rows");
            assert!(draft_pass_requests(max_rows) * DRAFT_BLOCK <= max_rows);
        }
    }

    /// **Mutation caught:** the whole drafter priced on each rank, the head's buffers on every rank or none, a share that
    /// does not divide answered.
    #[test]
    fn a_pairs_ranks_are_priced_their_shares_of_the_drafter() {
        let (mut shape, _) = test_drafter(5_376, 262_144);
        shape.hidden_dim = 10_752;
        let price = |rank, ranks| {
            drafter_device_bytes(
                &shape,
                DrafterProducts::Q8,
                (39, 256, 262_144),
                (rank, ranks),
                false,
                false,
            )
        };
        let whole = price(0, 1).expect("the whole drafter");
        let (first, second) = (
            price(0, 2).expect("rank zero"),
            price(1, 2).expect("rank one"),
        );
        assert!(first < whole && second < whole, "{first} {second} {whole}");
        let head = drafter_buffer_sizes(
            crate::engine::DrafterShare::of(&shape, 0, 2)
                .expect("a share")
                .shape(),
            DrafterProducts::Q8,
            (39, 256, 262_144),
            (false, true),
        )
        .len()
            - drafter_buffer_sizes(
                crate::engine::DrafterShare::of(&shape, 1, 2)
                    .expect("a share")
                    .shape(),
                DrafterProducts::Q8,
                (39, 256, 262_144),
                (false, false),
            )
            .len();
        assert_eq!(head, 2, "the logits and the picks");
        assert!(first > second, "rank zero holds the head's buffers");
        assert!(
            first + second > whole,
            "the context projection and the vectors are whole on both"
        );
        assert!(price(0, 3).is_err() && price(2, 3).is_err());
    }

    /// **Meta's DFlash 2 drafter for Muse Glimmer as its GGUF reads** (`tenta_serving::dflash::gguf`): five layers of 6,656
    /// over the target's taps 1, 13, 25, 37 and 49, no window of its own but one radius of 2,047, a selector.
    fn muse_drafter_shape() -> DFlashShape {
        DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 6_656,
            hidden_dim: 19_968,
            block_size: 16,
            mask_token: 201_818,
            target_layers: vec![1, 13, 25, 37, 49],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1_000_000.0,
            epsilon: 1e-5,
            conv_group: 16,
            radius: 2_047,
            vocabulary: 202_048,
            selector: Some(tenta_execution_artifact::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
            windows: Vec::new(),
        }
    }

    /// Compare every rank-local Q4_K row and column range, including the mixed Q8_0
    /// convolution and selector planes, with the artifact's independent copy plan.
    #[test]
    fn muse_shares_copy_the_artifacts_exact_device_ranges() {
        let shape = muse_drafter_shape();
        let layout = |s: &DFlashShape| {
            DFlashLayout::with_projections(s, DFlashEncoding::Q4K).expect("Q4_K layout")
        };
        let whole = layout(&shape);
        let pair = tenta_execution_artifact::dflash_rank_shares(&shape, 2).expect("pair");
        // Take the independent query and key cuts from an even fixture, then
        // supply the true uneven feed-forward boundaries in 256-column steps.
        let even = DFlashShape {
            hidden_dim: 80 * 256,
            ..shape.clone()
        };
        let mut grid = tenta_execution_artifact::dflash_rank_shares(&even, 4).expect("grid");
        assert_eq!(grid.len(), 4);
        for (rank, cut) in grid.iter_mut().enumerate() {
            assert_eq!(cut.query_rows, rank * 1024..(rank + 1) * 1024);
            assert_eq!(cut.kv_rows, rank * 256..(rank + 1) * 256);
            let bounds = &[0, 20, 40, 59, 78][rank..=rank + 1];
            cut.hidden = bounds[0] * 256..bounds[1] * 256;
        }
        for cuts in [pair, grid] {
            for (rank, cut) in cuts.iter().enumerate() {
                let share =
                    crate::engine::DrafterShare::of(&shape, rank, cuts.len()).expect("rank");
                let local = layout(share.shape());
                let expected: Vec<_> = whole
                    .rank_copies(&local, cut)
                    .expect("artifact ranges")
                    .into_iter()
                    .filter(|copy| copy.destination < local.device_bytes())
                    .map(|copy| (copy.destination, copy.source, copy.length))
                    .collect();
                // The artifact orders by destination. The uploader processes matrices before vectors.
                let mut actual = share.copies(&whole, &local).expect("device ranges");
                actual.sort_unstable_by_key(|piece| piece.0);
                assert_eq!(actual.len(), expected.len());
                for (piece, reference) in actual.iter().zip(expected) {
                    assert_eq!(*piece, reference, "rank {rank}");
                }
            }
        }
    }

    /// **Muse Glimmer's drafter is priced by its own products**: its `Q4_K` image takes less of the card than its `Q8_0`
    /// one, by the two images' difference less the wider per-token codes the `Q4_K` products keep; the `Q8_0` drafter
    /// keeps the codes of the head's proposal rows, Gemma 4's none; and grouped Q4_K shares include the head buffers only on rank zero.
    ///
    /// **Mutation caught:** a `Q4_K` image priced at `Q8_0`'s steps, a drafter's per-token codes left out or kept by
    /// Gemma 4's, a TP2 share missing the head charge.
    #[test]
    fn muse_glimmers_drafter_is_priced_by_its_products() {
        let shape = muse_drafter_shape();
        let dims = (16, 128, 131_072);
        let (q4k, q8) = (
            DrafterProducts::muse_glimmer(DFlashEncoding::Q4K),
            DrafterProducts::muse_glimmer(DFlashEncoding::Q8_0),
        );
        let price = |products| {
            drafter_device_bytes(&shape, products, dims, (0, 1), false, true).expect("one card")
        };
        let sizes = |products| drafter_buffer_sizes(&shape, products, dims, (true, true));
        let image = |encoding| {
            DFlashLayout::with_projections(&shape, encoding)
                .expect("the layout")
                .device_bytes() as u64
        };
        let (image_q4k, image_q8) = (image(DFlashEncoding::Q4K), image(DFlashEncoding::Q8_0));
        assert!(image_q4k * 3 < image_q8 * 2, "{image_q4k} {image_q8}");
        let buffers = |products| sizes(products).iter().sum::<u64>();
        let codes = buffers(q4k) - buffers(q8);
        assert!(codes > 0, "the products' codes are wider than the head's");
        assert!(
            price(q4k) < price(q8) && price(q8) - price(q4k) + codes >= image_q8 - image_q4k,
            "{} {} {codes}",
            price(q4k),
            price(q8)
        );
        let proposals = DRAFT_REQUESTS * (shape.block_size - 1);
        assert_eq!(
            sizes(q8).len(),
            sizes(DrafterProducts::Q8).len() + 3,
            "the head's codes"
        );
        assert!(
            sizes(q8)
                .windows(3)
                .any(|w| w == token_bytes((proposals, shape.model_dim)).map(|b| b as u64)),
            "the head's proposal rows of the drafter's width"
        );
        let rank_price =
            |rank| drafter_device_bytes(&shape, q4k, dims, (rank, 2), false, false).expect("TP2");
        assert!(rank_price(0) > rank_price(1));
        let prices: Vec<_> = (0..4)
            .map(|rank| {
                drafter_device_bytes(&shape, q4k, dims, (rank, 4), false, false).expect("grid")
            })
            .collect();
        assert!(prices[0] > prices[1] && prices[1] > prices[2]);
        assert_eq!(prices[2], prices[3]);
        assert!(drafter_device_bytes(&shape, q4k, dims, (0, 3), false, false).is_err());
        assert!(drafter_device_bytes(&shape, q8, dims, (0, 2), false, false).is_err());
    }

    /// **A plane's tile-major copy holds the image's own codes and scales**: an interleaved `Q8_0` matrix of 32 rows by 512
    /// columns (two row groups, two steps), its codes and scales read back out of the copy where the tile-major order puts
    /// them, every one equal to the image's.
    ///
    /// **Mutation caught:** the bias left on a code, a scale of another block or row, a step read from another row's
    /// offset.
    #[test]
    fn a_planes_tile_major_copy_holds_the_images_codes_and_scales() {
        use tenta_execution_artifact::{DFLASH_Q8_STEP_BYTES, dflash_q8_step_offset};
        let (rows, columns) = (32, 512);
        let steps = columns / 256;
        let mut image = vec![0_u8; rows * steps * DFLASH_Q8_STEP_BYTES];
        let code = |row: usize, column: usize| ((row * 31 + column * 7) % 251) as i8;
        let scale = |row: usize, block: usize| (row * 16 + block + 1) as f32 / 64.0;
        for row in 0..rows {
            for step in 0..steps {
                let at = dflash_q8_step_offset(row, step, steps);
                for block in 0..8 {
                    let half = tenta_quant::f32_to_fp16(scale(row, step * 8 + block)).to_le_bytes();
                    image[at + block * 2..at + block * 2 + 2].copy_from_slice(&half);
                }
                for within in 0..256 {
                    image[at + 16 + within] = (code(row, step * 256 + within) as u8) ^ 0x80;
                }
            }
        }
        let (codes, scales) = tile_major_plane(&image, rows, columns).unwrap();
        let row_major: Vec<u8> = (0..rows)
            .flat_map(|row| (0..columns).map(move |column| code(row, column) as u8))
            .collect();
        assert_eq!(
            codes,
            q8_gemm::q8_tile_major_repack(&row_major, rows, columns)
        );
        let expected: Vec<u8> = (0..rows)
            .flat_map(|row| {
                (0..columns / 32).flat_map(move |block| scale(row, block).to_le_bytes())
            })
            .collect();
        assert_eq!(scales, expected);
    }

    /// A value of the fixed pseudo-random sequence `seed` at `i`, in `[-1, 1)`.
    /// **One test on card 0 at a time**: the card tests here each open card 0, which the driver's exclusive hold gives one
    /// opener, so they take this turn first (the test runner's threads would otherwise refuse each other's card).
    static ONE_CARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn value(seed: u64, i: usize) -> f32 {
        let mut x = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        x ^= x >> 31;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 29;
        (x % 2_000_000) as f32 / 1_000_000.0 - 1.0
    }

    /// The host's half precision of `v` (round to nearest even), as the append's `cvt.rn.f16.f32`.
    fn half(v: f32) -> f32 {
        half_bits_to_f32(f32_to_half_bits(v))
    }

    fn f32_to_half_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mantissa = bits & 0x7f_ffff;
        if exponent <= 0 {
            // the test's values are never subnormal halves
            return sign;
        }
        let mut half = (exponent as u32) << 10 | (mantissa >> 13);
        let rest = mantissa & 0x1fff;
        if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) {
            half += 1;
        }
        sign | half as u16
    }

    fn half_bits_to_f32(h: u16) -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exponent = u32::from((h >> 10) & 0x1f);
        let mantissa = u32::from(h & 0x3ff);
        if exponent == 0 {
            return f32::from_bits(sign);
        }
        f32::from_bits(sign | (exponent + 127 - 15) << 23 | mantissa << 13)
    }

    /// **The product read from the image's steps answers the tile-major copy's bits** (`q8_step_gemm_f16` against
    /// `q8_gemm_f16_tiled` over [`tile_major_plane`], the copy the drafter held before): a drafter's feed-forward shape and
    /// a small odd one (row groups, steps and token tiles cut part way, scales over the half's range with subnormals), the
    /// same half activations; every output equal bit for bit, and a product of 130 rows equal to the first 130 rows of one
    /// of 200, and one of 16 rows (one seat's draft) the first 16 of 80 (five seats') and of 200 (a row's bits are the same
    /// beside other rows: the drafter's every `Q8_0` product runs here, [`NARROW_CAPTURE_ROWS`]).
    /// `q8_step_gemm_f16_wide` answers the same bits, so [`q8_gemm_f16::step_wide`]'s choice by a product's rows moves
    /// none.
    ///
    /// **Mutation caught:** a word of another row or column, a step's scale of the neighbouring block, the codes' bias
    /// taken twice, a step stride of another row group.
    #[test]
    #[ignore = "a GPU process: opens card 0"]
    fn the_product_over_the_images_steps_answers_the_tile_major_copys_bits() {
        use tenta_execution_artifact::{DFLASH_Q8_STEP_BYTES, dflash_q8_step_offset};
        let _turn = ONE_CARD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let card = Driver::load().unwrap().open(0).unwrap();
        let t = target_of(&card).unwrap();
        let mut keep = Vec::new();
        let steps_kernel = load_kernel(
            &card,
            e(q8_gemm_f16::q8_step_gemm_f16(t)).unwrap(),
            &mut keep,
        )
        .unwrap();
        let tiled = load_kernel(
            &card,
            e(q8_gemm_f16::q8_gemm_f16_tiled(t)).unwrap(),
            &mut keep,
        )
        .unwrap();
        let wide_kernel = load_kernel(
            &card,
            e(q8_gemm_f16::q8_step_gemm_f16_wide(t)).unwrap(),
            &mut keep,
        )
        .unwrap();
        let upload = |bytes: &[u8]| {
            let buffer = card.alloc(bytes.len().max(16)).unwrap();
            buffer.write(bytes).unwrap();
            buffer
        };
        for (seed, (n, k, m)) in [
            (1_u64, (96usize, 768usize, 130usize)),
            (2, (1_024, 5_376, 200)),
        ] {
            let steps = k / 256;
            let mut image = vec![0_u8; n * steps * DFLASH_Q8_STEP_BYTES];
            for row in 0..n {
                for step in 0..steps {
                    let at = dflash_q8_step_offset(row, step, steps);
                    for block in 0..8 {
                        let i = (row * steps + step) * 8 + block;
                        // scales over the half's range, a few subnormal
                        let scale = if i % 97 == 0 {
                            value(seed + 10, i).abs() * 6.0e-5
                        } else {
                            value(seed + 11, i) * 0.02
                        };
                        let bits = f32_to_half_bits(scale).to_le_bytes();
                        image[at + 2 * block..at + 2 * block + 2].copy_from_slice(&bits);
                    }
                    for within in 0..256 {
                        let code =
                            (value(seed + 12, (row * k) + step * 256 + within) * 127.0) as i8;
                        image[at + 16 + within] = (code as u8) ^ 0x80;
                    }
                }
            }
            let (codes, scales) = tile_major_plane(&image, n, k).unwrap();
            let x: Vec<u8> = (0..200 * k)
                .flat_map(|i| f32_to_half_bits(value(seed + 13, i) * 3.0).to_le_bytes())
                .collect();
            let (image_buffer, codes_buffer, scales_buffer, x_buffer) =
                (upload(&image), upload(&codes), upload(&scales), upload(&x));
            let out = card.alloc(200 * n * 4).unwrap();
            // 0 the tile-major copy, 1 the steps, 2 the steps on the wide tile
            let run = |road: u8, rows: usize| -> Vec<u8> {
                let steps_layout = road > 0;
                let c = if road == 2 {
                    q8_gemm_f16::f16_step_wide_launch_config(k as u32, n as u32, rows as u32)
                } else {
                    q8_gemm_f16::f16_launch_config(k as u32, n as u32, rows as u32)
                }
                .unwrap();
                let mut args = if steps_layout {
                    vec![Arg::Ptr(&image_buffer)]
                } else {
                    vec![Arg::Ptr(&codes_buffer), Arg::Ptr(&scales_buffer)]
                };
                args.extend([
                    Arg::Ptr(&x_buffer),
                    Arg::Ptr(&out),
                    Arg::U32(k as u32),
                    Arg::U32(n as u32),
                    Arg::U32(rows as u32),
                ]);
                // a launch that leaves an output unwritten must not pass on another road's bits
                out.write(&vec![0xff_u8; rows * n * 4]).unwrap();
                let kernel = match road {
                    0 => &tiled,
                    1 => &steps_kernel,
                    _ => &wide_kernel,
                };
                kernel
                    .launch(c.grid, c.block, c.dynamic_shared_bytes, &args, None)
                    .unwrap();
                card.synchronize().unwrap();
                let mut bytes = vec![0_u8; rows * n * 4];
                out.view(0, bytes.len()).unwrap().read(&mut bytes).unwrap();
                bytes
            };
            let want = run(0, m);
            let got = run(1, m);
            for (road, answer) in [(1, &got), (2, &run(2, m))] {
                let differing = want
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(answer.as_chunks::<4>().0)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    differing, 0,
                    "n {n} k {k} m {m} road {road}: outputs whose bits differ"
                );
            }
            assert!(
                want.as_chunks::<4>().0.iter().any(|w| *w != [0; 4]),
                "a product of zeros proves nothing"
            );
            for road in [1, 2] {
                let wide = run(road, 200);
                assert_eq!(
                    &wide[..m * n * 4],
                    &got[..],
                    "road {road}: a row's bits beside other rows"
                );
                // one seat's sixteen draft rows against five seats' eighty, across the 64 rows a small `f32` kernel
                // once took (the review of 4c2748e3a, its H3)
                assert_eq!(
                    &run(road, 80)[..16 * n * 4],
                    &run(road, 16)[..],
                    "road {road}: one seat's rows beside four other seats'"
                );
                assert_eq!(
                    &wide[..16 * n * 4],
                    &run(road, 16)[..],
                    "road {road}: one seat's rows beside other rows"
                );
            }
        }
    }

    /// **A drafter row's bits are its own at a radius edge, and a NaN reaches only the rows that see it**
    /// (`dflash_paged_attention_f16`, the review of 2026-12-13). One seat over a pool laid out in order:
    ///
    /// - logical row 2,048 under the sliding layers' radius of 2,047 is the same bits as the first row of its block, behind
    ///   one, two or three rows of it (its block at 2,048, 2,047, 2,046 or 2,045: a block's union starts at position 1 or
    ///   at 0, so a tile that followed the union would move the row's rescale points);
    /// - a NaN key and value at the block's sixth position leave the five rows before it the bits they have without it
    ///   on the causal layer, and make every row that sees it NaN (from the sixth on, and every row of the full layer);
    /// - a NaN key at context position 60 makes the rows whose radius reaches it NaN (the block at 2,100: rows 0 to 7)
    ///   and leaves rows 8 to 15 their bits without it.
    ///
    /// **Mutation caught:** the tiles started at the union's first position, the accumulation not held to the window, the
    /// not-finite score not forced to NaN.
    #[test]
    #[ignore = "a GPU process: opens card 0"]
    fn a_drafter_rows_bits_are_its_own_and_a_nan_reaches_only_the_rows_that_see_it() {
        let _turn = ONE_CARD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let card = Driver::load().unwrap().open(0).unwrap();
        let t = target_of(&card).unwrap();
        let mut keep = Vec::new();
        // z-lab's Gemma 4 31B drafter (eight heads a block) and its 12B drafter (four heads a block, two row groups)
        for (heads, kv_heads) in [(64usize, 8usize), (32, 8)] {
            let (head, block) = (128usize, DRAFT_BLOCK);
            let kernel = load_kernel(
                &card,
                e(dk::dflash_paged_attention_f16(
                    t,
                    dk::dflash_paged_heads_a_block(heads as u32, kv_heads as u32),
                ))
                .unwrap(),
                &mut keep,
            )
            .unwrap();
            let kv = kv_heads * head;
            let positions = 2_200 + 2 * block;
            let blocks = positions.div_ceil(block);
            let table: Vec<u32> = (0..blocks as u32).collect();
            let to_half = |v: &[f32]| -> Vec<u8> {
                v.iter()
                    .flat_map(|x| {
                        // a NaN is the half NaN (the helper rounds finite values only)
                        let bits = if x.is_nan() {
                            0x7E00
                        } else {
                            f32_to_half_bits(*x)
                        };
                        bits.to_le_bytes()
                    })
                    .collect()
            };
            let words = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let upload = |bytes: &[u8]| {
                let buffer = card.alloc(bytes.len().max(16)).unwrap();
                buffer.write(bytes).unwrap();
                buffer
            };
            let table_buffer = upload(
                &table
                    .iter()
                    .flat_map(|e| e.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let keys: Vec<f32> = (0..blocks * block * kv)
                .map(|i| half(value(1, i)))
                .collect();
            let values: Vec<f32> = (0..blocks * block * kv)
                .map(|i| half(value(2, i)))
                .collect();
            // a logical row's query, whatever row of its block it is
            let query_of = |logical: usize| -> Vec<f32> {
                (0..heads * head)
                    .map(|i| value(3, logical * heads * head + i) * 2.0)
                    .collect()
            };
            let out_buffer = card.alloc(block * heads * head * 4).unwrap();
            let scale = 1.0 / (head as f32).sqrt();
            // the block at `position`, keys and values as given, causal or not: every row's output
            let run = |position: usize, keys: &[f32], values: &[f32], causal: bool| -> Vec<f32> {
                let (k_buffer, v_buffer) = (upload(&to_half(keys)), upload(&to_half(values)));
                let query: Vec<f32> = (0..block)
                    .flat_map(|row| query_of(position + row))
                    .collect();
                let query_buffer = upload(&words(&query));
                let records = upload(
                    &[0_u32, position as u32, 0, 0]
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect::<Vec<u8>>(),
                );
                let c = dk::dflash_paged_attention_launch_config(
                    heads as u32,
                    kv_heads as u32,
                    block as u32,
                    1,
                );
                kernel
                    .launch(
                        c.grid,
                        c.block,
                        0,
                        &[
                            Arg::Ptr(&query_buffer),
                            Arg::Ptr(&k_buffer),
                            Arg::Ptr(&v_buffer),
                            Arg::Ptr(&out_buffer),
                            Arg::Ptr(&table_buffer),
                            Arg::Ptr(&records),
                            Arg::U32(heads as u32),
                            Arg::U32(kv_heads as u32),
                            Arg::U32(block as u32),
                            Arg::U32(u32::from(causal)),
                            Arg::U32(2_047),
                            Arg::U32(scale.to_bits()),
                        ],
                        None,
                    )
                    .unwrap();
                card.synchronize().unwrap();
                let mut bytes = vec![0_u8; block * heads * head * 4];
                out_buffer
                    .view(0, bytes.len())
                    .unwrap()
                    .read(&mut bytes)
                    .unwrap();
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| f32::from_le_bytes(*w))
                    .collect()
            };
            let span = heads * head;
            let row_bits = |out: &[f32], row: usize| -> Vec<u32> {
                out[row * span..(row + 1) * span]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            };
            // 1. logical row 2,048 alone and behind one to three rows of its block
            let alone = row_bits(&run(2_048, &keys, &values, true), 0);
            for behind in 1..=3 {
                let grouped = row_bits(&run(2_048 - behind, &keys, &values, true), behind);
                assert_eq!(
                    alone, grouped,
                    "row 2,048 behind {behind} rows of its block is not its bits alone"
                );
            }
            assert!(alone.iter().all(|b| f32::from_bits(*b).is_finite()));
            // 2. a NaN key and value at the block's sixth position
            let position = 1_000;
            let poisoned = |at: usize, value_too: bool| -> (Vec<f32>, Vec<f32>) {
                let (mut k, mut v) = (keys.clone(), values.clone());
                for c in 0..kv {
                    k[at * kv + c] = f32::NAN;
                    if value_too {
                        v[at * kv + c] = f32::NAN;
                    }
                }
                (k, v)
            };
            let (k_nan, v_nan) = poisoned(position + 5, true);
            let clean = run(position, &keys, &values, true);
            let dirty = run(position, &k_nan, &v_nan, true);
            for row in 0..block {
                if row < 5 {
                    assert_eq!(
                        row_bits(&clean, row),
                        row_bits(&dirty, row),
                        "row {row} sees the NaN of a future position"
                    );
                } else {
                    assert!(
                        dirty[row * span..(row + 1) * span]
                            .iter()
                            .all(|v| v.is_nan()),
                        "row {row} sees a NaN key and answers a number"
                    );
                }
            }
            let full = run(position, &k_nan, &v_nan, false);
            assert!(
                full.iter().all(|v| v.is_nan()),
                "the full layer sees the NaN and answers a number"
            );
            // 3. a NaN key at context position 60, the block at 2,100: rows 0 to 7 reach it, 8 to 15 do not
            let position = 2_100;
            let (k_nan, _) = poisoned(60, false);
            let clean = run(position, &keys, &values, true);
            let dirty = run(position, &k_nan, &values, true);
            for row in 0..block {
                if position + row <= 60 + 2_047 {
                    assert!(
                        dirty[row * span..(row + 1) * span]
                            .iter()
                            .all(|v| v.is_nan()),
                        "row {row} sees a NaN score and answers a number"
                    );
                } else {
                    assert_eq!(
                        row_bits(&clean, row),
                        row_bits(&dirty, row),
                        "row {row} past the NaN's radius changed"
                    );
                }
            }
            println!("radius edge, future NaN and radius NaN: every row its own");
        }
    }

    /// **A sliding row read through a ring row sees its radius and nothing behind it** (`dflash_paged_attention_f16` over
    /// the shared `DraftContexts::ring_windows` layout, 2026-12-09): a ring of [`draft_contexts::RING_BLOCKS`] blocks written
    /// position by position from zero through a draft block at 5,000 (so each slot holds the last position written to it,
    /// and the ring still holds 128 positions behind the first row's radius), read by one seat whose record names the
    /// ring's row (`ring[b mod RING_BLOCKS]` at block `b`). The keys behind each row's radius are four times larger than the
    /// window's, so one read there would dominate its softmax. Every output is within `2e-5` of an `f64` softmax over the
    /// row's own `q - 2047 ..= q`.
    ///
    /// **Mutation caught:** a walk from the block of `q - 2047` (it reads up to fifteen positions behind the radius).
    #[test]
    #[ignore = "a GPU process: opens card 0"]
    fn a_sliding_row_through_a_ring_row_reads_its_radius_alone() {
        use draft_contexts::{DRAFT_RADIUS, RING_BLOCKS};
        let _turn = ONE_CARD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let card = Driver::load().unwrap().open(0).unwrap();
        let t = target_of(&card).unwrap();
        let mut keep = Vec::new();
        let (heads, kv_heads, head, block) = (64usize, 8usize, 128usize, DRAFT_BLOCK);
        let kernel = load_kernel(
            &card,
            e(dk::dflash_paged_attention_f16(
                t,
                dk::dflash_paged_heads_a_block(heads as u32, kv_heads as u32),
            ))
            .unwrap(),
            &mut keep,
        )
        .unwrap();
        let kv = kv_heads * head;
        let position = 5_000_usize;
        // the ring's row over every block a draft at `position` reaches
        let entries = (position + 2 * block).div_ceil(block) + 1;
        let table: Vec<u32> = (0..entries).map(|b| (b % RING_BLOCKS) as u32).collect();
        let slots = RING_BLOCKS * block;
        let logical = |p: usize, c: usize, seed: u64| -> f32 {
            let v = value(seed, p * kv + c);
            if p + DRAFT_RADIUS < position {
                half(v * 4.0)
            } else {
                half(v)
            }
        };
        // positions 0 ..= position + 15 written in order: a slot holds the last position written to it
        let mut keys = vec![0.0_f32; slots * kv];
        let mut values = vec![0.0_f32; slots * kv];
        let mut holds = vec![usize::MAX; slots];
        for p in 0..position + block {
            let slot = table[p / block] as usize * block + p % block;
            holds[slot] = p;
            for c in 0..kv {
                keys[slot * kv + c] = logical(p, c, 1);
                values[slot * kv + c] = logical(p, c, 2);
            }
        }
        assert!(
            holds.iter().any(|&p| p + DRAFT_RADIUS < position),
            "the ring still holds positions behind the radius"
        );
        let to_half = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|x| f32_to_half_bits(*x).to_le_bytes())
                .collect()
        };
        let words = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let upload = |bytes: &[u8]| {
            let buffer = card.alloc(bytes.len().max(16)).unwrap();
            buffer.write(bytes).unwrap();
            buffer
        };
        let (k_buffer, v_buffer) = (upload(&to_half(&keys)), upload(&to_half(&values)));
        let table_buffer = upload(
            &table
                .iter()
                .flat_map(|e| e.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let query: Vec<f32> = (0..block * heads * head)
            .map(|i| value(3, i) * 2.0)
            .collect();
        let query_buffer = upload(&words(&query));
        let out_buffer = card.alloc(block * heads * head * 4).unwrap();
        let records = upload(
            &[0_u32, position as u32, 0, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let scale = 1.0 / (head as f32).sqrt();
        let c = dk::dflash_paged_attention_launch_config(
            heads as u32,
            kv_heads as u32,
            block as u32,
            1,
        );
        kernel
            .launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&query_buffer),
                    Arg::Ptr(&k_buffer),
                    Arg::Ptr(&v_buffer),
                    Arg::Ptr(&out_buffer),
                    Arg::Ptr(&table_buffer),
                    Arg::Ptr(&records),
                    Arg::U32(heads as u32),
                    Arg::U32(kv_heads as u32),
                    Arg::U32(block as u32),
                    Arg::U32(1),
                    Arg::U32(DRAFT_RADIUS as u32),
                    Arg::U32(scale.to_bits()),
                ],
                None,
            )
            .unwrap();
        card.synchronize().unwrap();
        let mut bytes = vec![0_u8; block * heads * head * 4];
        out_buffer
            .view(0, bytes.len())
            .unwrap()
            .read(&mut bytes)
            .unwrap();
        let got: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect();
        let mut checked = 0;
        for row in 0..block {
            let q_at = position + row;
            let low = q_at - DRAFT_RADIUS;
            for h in 0..heads {
                let kv_head = h / (heads / kv_heads);
                let q = &query[(row * heads + h) * head..][..head];
                let scores: Vec<f64> = (low..=q_at)
                    .map(|p| {
                        (0..head)
                            .map(|c| f64::from(q[c]) * f64::from(logical(p, kv_head * head + c, 1)))
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - most).exp()).collect();
                let total: f64 = weights.iter().sum();
                for c in 0..head {
                    let expected: f64 = (low..=q_at)
                        .zip(&weights)
                        .map(|(p, w)| w * f64::from(logical(p, kv_head * head + c, 2)))
                        .sum::<f64>()
                        / total;
                    let out = got[(row * heads + h) * head + c];
                    assert!(
                        (f64::from(out) - expected).abs() <= 2e-5 + 1e-4 * expected.abs(),
                        "row {row} head {h} column {c}: {out} against {expected}"
                    );
                    checked += 1;
                }
            }
        }
        println!("ring row: {checked} outputs within the bound of the radius alone");
    }

    /// **The paged drafter attention answers the host's definition** (`dflash_paged_attention_f16`, ADR-0016 amendment of
    /// 2026-12-07): three seats of one launch at their own positions and context bases, their blocks scattered over the
    /// pool through their table rows, under the sliding layers' causal radius of 2,047 (a seat past the window), the
    /// full layer's non-causal mask over the context and the block, and the non-causal radius of Muse Glimmer's drafter
    /// (mode 2: the radius below, the block's later rows above); every output within `2e-5` of an `f64` softmax over the
    /// same half keys and values, and each seat's rows the same bits alone as beside the others.
    #[test]
    #[ignore = "a GPU process: opens card 0"]
    fn the_paged_drafter_attention_answers_the_host_definition() {
        let _turn = ONE_CARD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let card = Driver::load().unwrap().open(0).unwrap();
        let t = target_of(&card).unwrap();
        let mut keep = Vec::new();
        // z-lab's Gemma 4 31B drafter (eight heads a block) and its 12B drafter (four heads a block, two row groups)
        for (heads, kv_heads) in [(64usize, 8usize), (32, 8)] {
            let (head, block) = (128usize, DRAFT_BLOCK);
            let kernel = load_kernel(
                &card,
                e(dk::dflash_paged_attention_f16(
                    t,
                    dk::dflash_paged_heads_a_block(heads as u32, kv_heads as u32),
                ))
                .unwrap(),
                &mut keep,
            )
            .unwrap();
            let kv = kv_heads * head;
            // (block position, context base) a seat: one short, one past the window, one started past zero
            let seats = [(37usize, 0usize), (2_100, 0), (900, 600)];
            let row_blocks: Vec<usize> = seats
                .iter()
                .map(|(position, _)| (position + 2 * block).div_ceil(block))
                .collect();
            let blocks: usize = row_blocks.iter().sum();
            // a scattered pool: seat s's entry j is the block `order[...]`, a fixed permutation of the pool
            let order: Vec<u32> = {
                let mut order: Vec<u32> = (0..blocks as u32).collect();
                for i in (1..order.len()).rev() {
                    let j = (value(7, i).abs() * (i + 1) as f32) as usize % (i + 1);
                    order.swap(i, j);
                }
                order
            };
            let mut table = Vec::new();
            let mut row_at = Vec::new();
            for rows in &row_blocks {
                row_at.push(table.len());
                table.extend_from_slice(&order[table.len()..table.len() + rows]);
            }
            let positions = blocks * block;
            let keys: Vec<f32> = (0..positions * kv).map(|i| half(value(1, i))).collect();
            let values: Vec<f32> = (0..positions * kv).map(|i| half(value(2, i))).collect();
            let to_half = |v: &[f32]| -> Vec<u8> {
                v.iter()
                    .flat_map(|x| f32_to_half_bits(*x).to_le_bytes())
                    .collect()
            };
            let words = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let upload = |bytes: &[u8]| {
                let buffer = card.alloc(bytes.len().max(16)).unwrap();
                buffer.write(bytes).unwrap();
                buffer
            };
            let (k_buffer, v_buffer) = (upload(&to_half(&keys)), upload(&to_half(&values)));
            let table_buffer = upload(
                &table
                    .iter()
                    .flat_map(|e| e.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let rows = seats.len() * block;
            let query: Vec<f32> = (0..rows * heads * head)
                .map(|i| value(3, i) * 2.0)
                .collect();
            let query_buffer = upload(&words(&query));
            let out_buffer = card.alloc(rows * heads * head * 4).unwrap();
            let scale = 1.0 / (head as f32).sqrt();
            let physical = |seat: usize, p: usize| -> usize {
                table[row_at[seat] + p / block] as usize * block + p % block
            };
            let run = |chosen: &[usize], causal: u32| -> Vec<f32> {
                let mut records = Vec::new();
                let mut q = Vec::new();
                for &seat in chosen {
                    let (position, base) = seats[seat];
                    for word in [row_at[seat] as u32, position as u32, base as u32, 0] {
                        records.extend_from_slice(&word.to_le_bytes());
                    }
                    q.extend_from_slice(
                        &query[seat * block * heads * head..(seat + 1) * block * heads * head],
                    );
                }
                let records = upload(&records);
                query_buffer
                    .view(0, q.len() * 4)
                    .unwrap()
                    .write(&words(&q))
                    .unwrap();
                let c = dk::dflash_paged_attention_launch_config(
                    heads as u32,
                    kv_heads as u32,
                    block as u32,
                    chosen.len() as u32,
                );
                kernel
                    .launch(
                        c.grid,
                        c.block,
                        0,
                        &[
                            Arg::Ptr(&query_buffer),
                            Arg::Ptr(&k_buffer),
                            Arg::Ptr(&v_buffer),
                            Arg::Ptr(&out_buffer),
                            Arg::Ptr(&table_buffer),
                            Arg::Ptr(&records),
                            Arg::U32(heads as u32),
                            Arg::U32(kv_heads as u32),
                            Arg::U32(block as u32),
                            Arg::U32(causal),
                            Arg::U32(2_047),
                            Arg::U32(scale.to_bits()),
                        ],
                        None,
                    )
                    .unwrap();
                card.synchronize().unwrap();
                let mut bytes = vec![0_u8; chosen.len() * block * heads * head * 4];
                out_buffer
                    .view(0, bytes.len())
                    .unwrap()
                    .read(&mut bytes)
                    .unwrap();
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| f32::from_le_bytes(*w))
                    .collect()
            };
            for causal in [1_u32, 0, 2] {
                let together = run(&[0, 1, 2], causal);
                let mut checked = 0;
                for seat in 0..seats.len() {
                    let (position, base) = seats[seat];
                    let alone = run(&[seat], causal);
                    let span = block * heads * head;
                    assert!(
                        alone
                            .iter()
                            .map(|v| v.to_bits())
                            .eq(together[seat * span..(seat + 1) * span]
                                .iter()
                                .map(|v| v.to_bits())),
                        "seat {seat} (causal {causal}): its rows alone are not its rows beside the others"
                    );
                    for row in 0..block {
                        let q_at = position + row;
                        let (low, high) = match causal {
                            1 => (base.max(q_at.saturating_sub(2_047)), q_at),
                            2 => (base.max(q_at.saturating_sub(2_047)), position + block - 1),
                            _ => (base, position + block - 1),
                        };
                        for h in 0..heads {
                            let kv_head = h / (heads / kv_heads);
                            let q = &query[((seat * block + row) * heads + h) * head..][..head];
                            let scores: Vec<f64> = (low..=high)
                                .map(|p| {
                                    let k =
                                        &keys[physical(seat, p) * kv + kv_head * head..][..head];
                                    q.iter()
                                        .zip(k)
                                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                                        .sum::<f64>()
                                        * f64::from(scale)
                                })
                                .collect();
                            let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let weights: Vec<f64> =
                                scores.iter().map(|s| (s - most).exp()).collect();
                            let total: f64 = weights.iter().sum();
                            for c in 0..head {
                                let expected: f64 = (low..=high)
                                    .zip(&weights)
                                    .map(|(p, w)| {
                                        w * f64::from(
                                            values[physical(seat, p) * kv + kv_head * head + c],
                                        )
                                    })
                                    .sum::<f64>()
                                    / total;
                                let got = alone[(row * heads + h) * head + c];
                                assert!(
                                    (f64::from(got) - expected).abs()
                                        <= 2e-5 + 1e-4 * expected.abs(),
                                    "seat {seat} row {row} head {h} column {c} (causal {causal}): {got} against {expected}"
                                );
                                checked += 1;
                            }
                        }
                    }
                }
                println!(
                    "causal {causal}: {checked} outputs within the bound, every seat's rows alone as together"
                );
            }
        }
    }
}
