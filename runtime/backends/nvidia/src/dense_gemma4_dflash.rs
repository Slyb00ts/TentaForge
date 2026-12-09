// =============================================================================
// File: dense_gemma4_dflash.rs
// Description: Gemma 4 31B's DFlash drafter (z-lab/gemma-4-31B-it-DFlash) inside Gemma 4's program of NVIDIA's dense
//              engine: the device side of the shared plan (`tenta_pool_runtime::draft_contexts`): the drafter's image and
//              buffers on the card, the capture of the six taps inside Gemma's pass, the append of a pass's rows to the
//              drafter's paged context pool, and the draft pass of five Qwen 3 layers over Gemma's raw word rows and its tied
//              head, in the encoding the release holds its word table in (`Q6_K`, affine or `BF16`).
// Example: engine.attach_gemma4_drafter(&shape, &image)?; let proposals = engine.gemma4_draft(seat, position, anchor, 15)?;
// =============================================================================

//! **A child of Gemma's program, not a second engine** (ADR-0016 amendment of 2026-12-07, AMD's design): Gemma's pass
//! copies the residual after each layer the drafter names into its capture ([`Gemma4Drafter::capture`], queued inside the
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
//! **A draft** gathers the raw word rows of `[anchor, mask × 15]` through Gemma's own gather of its word table, in
//! whatever encoding the release holds it (`Gemma4Part::word_rows`: the GGUF's `Q6_K`, an MLX release's affine table, a
//! `BF16` one; no embedding scale: the publisher feeds the table's rows), runs the five layers (the attention over every seat of the pass in one launch,
//! `dflash_paged_attention_f16`: the four sliding layers causal under a radius of 2,047, the full layer non-causal over the
//! seat's whole context and its block), the drafter's final norm through Gemma's head norm, Gemma's tied head in the same encoding
//! (`Gemma4Part::head_rows`) and the greedy pick. The target's bits never read a draft; a draft's rows differ between
//! encodings as the tables do. The drafter's soft-cap changes no greedy proposal, so none is applied.
//!
//! Nothing here is exact against another engine: the target's verify decides every token, so a wrong or stale draft only
//! costs speed. Every kernel still has one fixed order, so a draft is a function of its inputs.

use std::collections::HashMap;
use std::sync::Arc;

use tenta_execution_artifact::{DFlashLayout, DFlashMatrix, DFlashShape, DFlashVector};
use tenta_pool_runtime::draft_contexts::{
    self, CONTEXT_EXTENT_BLOCKS, ContextAppend, DRAFT_BLOCK, DRAFT_REQUESTS, DraftContexts,
    DrafterBuffers,
};

use super::{Gemma4Part, R, view};
use crate::driver::{
    Arg, Card, DeviceBuffer, DeviceView, Function, GrowableBuffer, LoadedModule, Stream,
};
use crate::emitter::kernels::dflash as dk;
use crate::emitter::kernels::{
    elementwise, encoder_flash, greedy_pick, q8_gemm_f16, rms_norm, rotary,
};
use crate::engine::{EngineError, StepRow, e, f, fail, held, load_kernel, target_of};

/// **Rows a product runs through the small `f32` kernel at most** (the contraction split over a block's warps), which keep
/// its bits (one client's draft, a decode round's append). **A product past them runs on the matrix unit** (a prompt
/// chunk's append, a wide verify round's, a draft pass of more than four seats) over its activations rounded to half,
/// reading the matrix where the image holds it (`q8_step_gemm_f16`: each tile's codes and block scales taken from the
/// image's steps in the kernel, no second copy of the weights), as AMD's drafter runs its products over half rows. At
/// eight clients on the GB10 the draft pass of eight seats took 76 ms on the `f32` kernels, the verify round beside it
/// 170 ms against a plain step of 121, and the round gate stepped plain. A draft's proposals are the only thing that reads
/// them: the target's bits never do.
const SMALL_PRODUCT_ROWS: u32 = 64;
/// **The prompt passes whose appends wait for the drafter's next use at most** (module doc): a slot each, its six taps in half
/// precision, its positions and its append items (66 MB a slot at Gemma 4 31B's 1,024-row prompt pass). Eight hold a prompt
/// of 8,192 positions whole; a longer prompt appends its oldest waiting pass before each pass past the eighth.
const DEFERRED_PROMPT_PASSES: usize = 8;
/// The bytes of the append items of one append (32 bytes an item): every layer's keys and values of up to 256 block
/// segments.
const ITEMS_BYTES: usize = 256 << 10;
/// Bytes of one pick record.
const PICK_RECORD_BYTES: usize = std::mem::size_of::<tenta_device::plugin::repr::GreedyPickRepr>();

fn refused(message: impl Into<String>) -> EngineError {
    EngineError(message.into())
}

/// **What the drafter's attach allocates on its card besides its image**, for a target of passes of `rows` rows over a
/// served window of `window` positions: the shared table's buffers (`DrafterBuffers`), the normed keys and queries, both rotary tables, the block table, the seats' records, the append
/// items, the positions, the ids and the picks, and the half staging of the products on the matrix unit. The pool's two
/// arenas a layer are in it only where `contexts_in_p` is not: under the one byte budget every extent of them is a record
/// of the card's `P`, mapped as a promised seat's context takes it ([`Gemma4Drafter::draw_contexts_on`]).
#[must_use]
pub fn gemma4_drafter_buffer_sizes(
    shape: &DFlashShape,
    rows: usize,
    window: usize,
    contexts_in_p: bool,
) -> Vec<u64> {
    let b = DrafterBuffers::of(shape, rows, narrow_rows(rows));
    let draft_rows = DRAFT_REQUESTS * DRAFT_BLOCK;
    let appended = rows.max(draft_rows);
    let positions = window + 2 * DRAFT_BLOCK;
    let rotary = (positions * shape.head_dim / 2 * 4) as u64;
    let seats_table = draft_contexts::geometry_blocks(window, 1) * 4;
    let arenas = if contexts_in_p { 0 } else { 2 * shape.layers };
    let mut sizes = vec![context_arena_reserved(b.arena, shape.kv_width()) as u64; arenas];
    // the prompt slots: the six taps in half, the positions, the items
    for _ in 0..DEFERRED_PROMPT_PASSES {
        sizes.extend([
            slot_capture_bytes(shape, rows) as u64,
            (rows * 4) as u64,
            ITEMS_BYTES as u64,
        ]);
    }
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
            b.logits,
            // the normed keys, the normed queries, the gated product's rows
            appended * shape.kv_width() * 4,
            draft_rows * shape.query_width() * 4,
            draft_rows * shape.hidden_dim * 4,
            // the proposal rows, the ids, the positions, the records, the items, the picks
            DRAFT_REQUESTS * (DRAFT_BLOCK - 1) * shape.model_dim * 4,
            draft_rows * 4,
            appended * 4,
            DRAFT_REQUESTS * dk::DFLASH_PAGED_RECORD_WORDS as usize * 4,
            ITEMS_BYTES,
            DRAFT_REQUESTS * (DRAFT_BLOCK - 1) * PICK_RECORD_BYTES,
        ]
        .into_iter()
        .map(|bytes| bytes as u64),
    );
    sizes.push(rotary);
    sizes.push(rotary);
    // the half rows of the products on the matrix unit (which read the image's own steps)
    sizes.push(b.tile as u64);
    // the block table: a row of every seat's entries (priced at the seats' rows the table holds: at most the pool's
    // blocks over the seats, `seats_table` a seat; the attach charges what it cuts)
    sizes.push(seats_table as u64);
    sizes
}

/// **The device bytes Gemma 4's drafter takes on an NVIDIA card**: its image's card part and every buffer its attach cuts
/// ([`gemma4_drafter_buffer_sizes`]) at what the card's allocations take (`held::held_bytes`), for a target of `seats` seats
/// and passes of `rows` rows over a window of `window` positions on an `integrated` card or not, its context pool left out
/// where `contexts_in_p` (the one byte budget).
///
/// # Errors
/// A shape whose layout the image refuses.
pub fn gemma4_drafter_device_bytes(
    shape: &DFlashShape,
    (seats, rows, window): (usize, usize, usize),
    integrated: bool,
    contexts_in_p: bool,
) -> R<u64> {
    let layout = DFlashLayout::of(shape).map_err(fail)?;
    let mut sizes = gemma4_drafter_buffer_sizes(shape, rows, window, contexts_in_p);
    // the table holds every seat's row
    if let Some(table) = sizes.last_mut() {
        *table = (*table).saturating_mul(seats.max(1) as u64);
    }
    sizes.push(layout.device_bytes() as u64);
    Ok(held::held_bytes(sizes, integrated))
}

/// **An arena's reservation**: `arena` bytes in whole extents of [`CONTEXT_EXTENT_BLOCKS`] blocks of a key row of
/// `kv_width` (the attach's own extent).
const fn context_arena_reserved(arena: usize, kv_width: usize) -> usize {
    let extent = context_extent_bytes(kv_width);
    arena.div_ceil(extent) * extent
}

/// The bytes of one extent of one arena at a key row of `kv_width`, half precision.
const fn context_extent_bytes(kv_width: usize) -> usize {
    CONTEXT_EXTENT_BLOCKS * DRAFT_BLOCK * kv_width * 2
}

/// **The rows the `f32` capture holds**: a pass of at most [`SMALL_PRODUCT_ROWS`] rows that is not a prompt's captures there
/// (its products run the `f32` kernels); every other pass captures in half into a prompt slot.
fn narrow_rows(rows: usize) -> usize {
    rows.min(SMALL_PRODUCT_ROWS as usize)
}

/// Bytes of one prompt slot's capture: the six taps of `rows` rows in half precision.
fn slot_capture_bytes(shape: &DFlashShape, rows: usize) -> usize {
    shape.target_layers.len() * rows * shape.model_dim * 2
}

/// The drafter's kernels, loaded for its card's target.
struct DrafterKernels {
    _modules: Vec<Arc<LoadedModule>>,
    q8_small: Function,
    /// `q8_step_gemm_f16` and `f32_to_f16_rows`: the products past [`SMALL_PRODUCT_ROWS`] rows.
    q8_half: Function,
    to_half: Function,
    append: Function,
    attention: Function,
    copy: Function,
    rms: Function,
    rotary: Function,
    add: Function,
    silu: Function,
}

impl DrafterKernels {
    fn load(card: &Arc<Card>) -> R<Self> {
        let t = target_of(card)?;
        let mut keep = Vec::new();
        Ok(Self {
            q8_small: load_kernel(card, e(dk::q8_step_gemm_small(t))?, &mut keep)?,
            q8_half: load_kernel(card, e(q8_gemm_f16::q8_step_gemm_f16(t))?, &mut keep)?,
            to_half: load_kernel(card, e(encoder_flash::f32_to_f16_rows(t))?, &mut keep)?,
            append: load_kernel(card, e(dk::dflash_append_many_f16(t))?, &mut keep)?,
            attention: load_kernel(card, e(dk::dflash_paged_attention_f16(t))?, &mut keep)?,
            copy: load_kernel(card, e(dk::copy_f32(t))?, &mut keep)?,
            rms: load_kernel(card, e(rms_norm::rms_norm_f32(t))?, &mut keep)?,
            rotary: load_kernel(card, e(rotary::rotary_f32(t))?, &mut keep)?,
            add: load_kernel(card, e(elementwise::residual_add_f32(t))?, &mut keep)?,
            silu: load_kernel(card, e(elementwise::silu_gate_f32(t))?, &mut keep)?,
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

/// **Where the pass being queued captures its taps** ([`Gemma4Drafter::before_pass`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureTo {
    /// The `f32` capture ([`Work::capture`]): a pass of at most [`SMALL_PRODUCT_ROWS`] rows that is not a prompt's.
    Narrow,
    /// Prompt slot `slot` in half precision; `waits` an append that waits for the drafter's next use (a prompt pass's).
    Slot { slot: usize, waits: bool },
}

/// **An append that waits for the drafter's next use**: its slot (whose positions and items are on the card), its rows, its
/// segments and the seats it writes.
struct WaitingAppend {
    slot: usize,
    rows: usize,
    segments: usize,
    seats: Vec<usize>,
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
    logits: DeviceBuffer,
    ids: DeviceBuffer,
    positions: DeviceBuffer,
    records: DeviceBuffer,
    items: DeviceBuffer,
    picks: DeviceBuffer,
}

/// **Gemma 4's drafter on one NVIDIA card**: its image, its kernels, its context pool and its pass buffers.
pub(crate) struct Gemma4Drafter {
    shape: DFlashShape,
    layout: DFlashLayout,
    image: DeviceBuffer,
    kernels: DrafterKernels,
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    /// The positions the rotary tables reach.
    table_positions: usize,
    /// Each layer's keys and values, `[blocks + 1][16][kv_width]` half precision: views of [`Self::arenas`].
    keys: Vec<DeviceBuffer>,
    values: Vec<DeviceBuffer>,
    /// **Every layer's keys then its values, reserved whole and mapped an extent at a time** ([`CONTEXT_EXTENT_BLOCKS`]):
    /// each extent a record of the card's `P` where the target is under the one byte budget ([`Self::draw_contexts_on`]),
    /// the extent of the block past the pool mapped there at once; the whole pool mapped beside a target with no budget.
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
    /// The prompt slots, and where the pass being queued captures.
    slots: Vec<PromptSlot>,
    capture_to: CaptureTo,
    /// **The appends that wait for the drafter's next use**, in the order they were planned.
    waiting: std::collections::VecDeque<WaitingAppend>,
    /// **Each seat's verify run on the card**: the position its run began at, for its commit.
    verifying: HashMap<usize, usize>,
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

impl Gemma4Drafter {
    /// **Cuts the drafter on `card`** for a target of `seats` seats, passes of `rows` rows and a window of `window`
    /// positions, from its image (its card part uploaded here) laid out for `shape`.
    pub(crate) fn new(
        card: &Arc<Card>,
        shape: &DFlashShape,
        image: &[u8],
        (seats, rows, window): (usize, usize, usize),
    ) -> R<Self> {
        if !draft_contexts::gemma4_drafter_shape(shape) {
            return Err(refused(
                "the drafter is not Gemma 4 31B's DFlash geometry: sixty-four heads of 128 over eight, layers of radius \
                 2047 or no mask, no convolution",
            ));
        }
        let layout = DFlashLayout::of(shape).map_err(fail)?;
        let device_bytes = layout.device_bytes();
        let card_part = image
            .get(..device_bytes)
            .ok_or_else(|| refused("the drafter's image is shorter than its layout"))?;
        let count = held::Held::open(card, held::HeldKind::Drafter);
        let image_buffer = held::drafter_upload(card, card_part)?;
        let weights = count.taken();
        let kernels = DrafterKernels::load(card)?;
        let table_positions = window + 2 * DRAFT_BLOCK;
        let (cos, sin) = rotary::rotary_table(shape.rope_base, shape.head_dim, table_positions);
        let words = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let shared = DrafterBuffers::of(shape, rows, rows);
        let (d, kv, qw) = (shape.model_dim, shape.kv_width(), shape.query_width());
        let draft_rows = DRAFT_REQUESTS * DRAFT_BLOCK;
        let appended = rows.max(draft_rows);
        let alloc = |bytes: usize| held::drafter_alloc(card, bytes);
        // (each arena reserved whole and backed by none: [`Self::draw_contexts_on`] maps it)
        let extent_bytes = context_extent_bytes(kv);
        let reserved = context_arena_reserved(shared.arena, kv);
        let mut arenas = Vec::with_capacity(2 * shape.layers);
        for _ in 0..2 * shape.layers {
            arenas.push(
                card.reserve_growable(reserved, extent_bytes)
                    .map_err(fail)?,
            );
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
            compact: alloc(DRAFT_REQUESTS * (DRAFT_BLOCK - 1) * d * 4)?,
            logits: alloc(shared.logits)?,
            ids: alloc(draft_rows * 4)?,
            positions: alloc(appended * 4)?,
            records: alloc(DRAFT_REQUESTS * dk::DFLASH_PAGED_RECORD_WORDS as usize * 4)?,
            items: alloc(ITEMS_BYTES)?,
            picks: alloc(DRAFT_REQUESTS * (DRAFT_BLOCK - 1) * PICK_RECORD_BYTES)?,
        };
        let mut slots = Vec::with_capacity(DEFERRED_PROMPT_PASSES);
        for _ in 0..DEFERRED_PROMPT_PASSES {
            slots.push(PromptSlot {
                capture: alloc(slot_capture_bytes(shape, rows))?,
                positions: alloc(rows * 4)?,
                items: alloc(ITEMS_BYTES)?,
            });
        }
        let cos = held::drafter_upload(card, &words(&cos))?;
        let sin = held::drafter_upload(card, &words(&sin))?;
        let contexts = DraftContexts::new(seats, window, kv).map_err(fail)?;
        let mirror = contexts.table_bytes();
        let table = held::drafter_upload(card, &mirror)?;
        let (bytes, small) = count.close();
        Ok(Self {
            shape: shape.clone(),
            layout,
            image: image_buffer,
            kernels,
            cos,
            sin,
            table_positions,
            keys,
            values,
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
            waiting: std::collections::VecDeque::new(),
            verifying: HashMap::new(),
            _small: small,
            _accounts: held::class_accounts(card, weights, bytes.saturating_sub(weights)),
        })
    }

    /// **The context pool draws on `account` from now on** (the target card's one byte budget: AMD's `draw_contexts_on`, the
    /// coordinator's design of 2026-12-08): nothing is mapped now, every extent is mapped as a promised seat's context takes
    /// it, and the extent of the block past the pool with the pool's last ([`Self::map_pool_extent`]), so a budget never
    /// refuses the drafter at its attach. Beside a target with no budget the pool and the block past it are mapped now
    /// ([`DraftContexts::arena_extents`]) and counted with the drafter's buffers. What was mapped before goes back first (a
    /// drafter attached before its target joined the ledger); a context held refuses before anything changes.
    ///
    /// # Errors
    /// A context held (nothing changed), or with no budget an extent the card refuses (nothing of the pool left mapped).
    pub(crate) fn draw_contexts_on(
        &mut self,
        card: &Arc<Card>,
        account: Option<&Arc<tenta_cache::device_ledger::Account>>,
    ) -> R<()> {
        if account.is_some() {
            self.contexts
                .back_in_extents(CONTEXT_EXTENT_BLOCKS)
                .map_err(fail)?;
        }
        let slots = self.slots();
        self.unmap_extents(0..slots);
        self.whole_pool.clear();
        let Some(account) = account else {
            let whole = self
                .contexts
                .arena_extents(CONTEXT_EXTENT_BLOCKS)
                .min(slots);
            for extent in 0..whole {
                if let Err(error) = self.map_extent(extent) {
                    self.unmap_extents(0..slots);
                    return Err(error);
                }
            }
            let mapped: usize = self.arenas.iter().map(GrowableBuffer::mapped_bytes).sum();
            self.whole_pool = held::class_accounts(card, 0, mapped as u64);
            return Ok(());
        };
        // (nothing is mapped, so no attach is refused)
        for arena in &mut self.arenas {
            arena.attach_account(Arc::clone(account)).map_err(fail)?;
        }
        Ok(())
    }

    /// **The extents mapped with pool extent `extent`**: itself, and with the pool's last the extent past it where the block
    /// past the pool begins one of its own.
    fn extent_span(&self, extent: usize) -> std::ops::Range<usize> {
        let past = self
            .contexts
            .arena_extents(CONTEXT_EXTENT_BLOCKS)
            .min(self.slots());
        if extent + 1 == self.contexts.pool_extents() {
            extent..past.max(extent + 1)
        } else {
            extent..extent + 1
        }
    }

    /// Maps pool extent `extent` and what goes with it ([`Self::extent_span`]); none where one refuses.
    fn map_pool_extent(&mut self, extent: usize) -> R<()> {
        let span = self.extent_span(extent);
        for at in span.clone() {
            if let Err(error) = self.map_extent(at) {
                self.unmap_extents(span.start..at);
                return Err(error);
            }
        }
        Ok(())
    }

    /// The extents every arena is reserved in.
    fn slots(&self) -> usize {
        self.arenas
            .first()
            .map_or(0, |arena| arena.reserved() / self.extent_bytes)
    }

    /// Maps extent `extent` of every arena, zeroed (a masked row's value must be finite); none where one refuses.
    fn map_extent(&mut self, extent: usize) -> R<()> {
        let at = extent * self.extent_bytes;
        for index in 0..self.arenas.len() {
            if let Err(error) = self.arenas[index].map(at, self.extent_bytes) {
                self.unmap_extents(extent..extent + 1);
                return Err(fail(error));
            }
        }
        Ok(())
    }

    /// Unmaps `extents` of every arena (an extent with no memory is passed over).
    fn unmap_extents(&mut self, extents: std::ops::Range<usize>) {
        let (at, len) = (
            extents.start * self.extent_bytes,
            extents.len() * self.extent_bytes,
        );
        for arena in &mut self.arenas {
            let _ = arena.unmap(at, len);
        }
    }

    /// **Backs the extents `wanted` more blocks take past the free ones** (the shared `DraftContexts::extents_for`), as far
    /// as the budget maps them: a refused extent leaves the pool where it stood, and a context that finds no block drafts
    /// nothing (the target's blocks come first).
    fn back_blocks(&mut self, wanted: usize) {
        let extents = self.contexts.extents_for(wanted);
        if extents == 0 {
            return;
        }
        let from = self.contexts.backed_extents();
        let mut backed = from;
        for extent in from..from + extents {
            match self.map_pool_extent(extent) {
                Ok(()) => {
                    backed = extent + 1;
                    self.told_short = false;
                }
                Err(error) => {
                    if !self.told_short {
                        eprintln!(
                            "tenta-backend-nvidia gemma4_drafter_extent_short backed={from} wanted={extents} {}",
                            error.0
                        );
                        self.told_short = true;
                    }
                    break;
                }
            }
        }
        let _ = self.contexts.grow_to(backed);
    }

    /// **Backs the extents the promised seats' contexts take** (`promised`, each seat's promised positions; the shared
    /// `DraftContexts::promised_extents`), at the promise and not in a pass. `false` where an extent the budget refused
    /// stopped it (the extents mapped before it stay).
    pub(crate) fn back_promised(&mut self, promised: &[usize]) -> bool {
        let wanted = self.contexts.promised_extents(promised.iter().copied());
        let from = self.contexts.backed_extents();
        let mut backed = from;
        let mut whole = true;
        for extent in from..wanted {
            if self.map_pool_extent(extent).is_err() {
                whole = false;
                break;
            }
            backed = extent + 1;
        }
        let _ = self.contexts.grow_to(backed);
        whole
    }

    /// **Gives back the backed extents no block holds**, from the top, each unmapped before the pool shrinks past it: an
    /// extent whose unmap the card refused stays backed, and the extents given are the ones unmapped. An extent left part
    /// mapped (one arena refused after another gave) is out of reach too, and its next map maps what it lacks.
    pub(crate) fn give_back_spare_extents(&mut self) -> usize {
        let spare = self.contexts.spare_extents(0);
        if spare == 0 {
            return 0;
        }
        let backed = self.contexts.backed_extents();
        let mut kept = backed;
        let mut given = 0;
        for extent in (backed - spare..backed).rev() {
            let span = self.extent_span(extent);
            let (at, len) = (
                span.start * self.extent_bytes,
                span.len() * self.extent_bytes,
            );
            let mut refused = None;
            for (index, arena) in self.arenas.iter_mut().enumerate() {
                if arena.unmap(at, len).is_err() {
                    refused = Some(index);
                    break;
                }
            }
            match refused {
                None => {
                    kept = extent;
                    given += 1;
                }
                Some(0) => break,
                Some(_) => {
                    kept = extent;
                    break;
                }
            }
        }
        if self.contexts.shrink_to(kept).is_err() {
            return 0;
        }
        given
    }

    /// The bytes of `P` one extent of every arena takes (in the card's granules).
    fn extent_charge(&self) -> u64 {
        self.arenas.len() as u64
            * self
                .arenas
                .first()
                .map_or(0, |arena| arena.extent_bytes() as u64)
    }

    /// **The bytes of `P` the promised seats' contexts still want mapped** (`promised`, each seat's promised positions): the
    /// extents they need past those backed, the block past the pool's with the last ([`Self::extent_span`]). Zero for a
    /// pool mapped whole.
    pub(crate) fn record_bytes_wanted(&self, promised: &[usize]) -> u64 {
        let wanted = self.contexts.promised_extents(promised.iter().copied());
        let extents: usize = (self.contexts.backed_extents()..wanted)
            .map(|extent| self.extent_span(extent).len())
            .sum();
        extents as u64 * self.extent_charge()
    }

    /// The bytes of `P` the backed extents no block holds take (a room road's to give back).
    pub(crate) fn spare_context_bytes(&self) -> u64 {
        self.contexts.spare_extents(0) as u64 * self.extent_charge()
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

    /// **A seat let go**: its context and its pending run gone, and its waiting appends with it ([`Self::drop_waiting`]).
    pub(crate) fn release(&mut self, seat: usize) {
        self.verifying.remove(&seat);
        self.contexts.release(seat);
        self.drop_waiting(seat);
    }

    /// **`seat`'s waiting appends are of a context it no longer holds** (let go, or started again from position zero): a
    /// waiting append that writes no other seat is dropped, its launches never queued (its blocks went back with the seat's
    /// context; an append queued later is queued behind every one still waiting). A warm seat's next prompt so never runs
    /// the last prompt's appends, nor waits for them when the slots are full.
    fn drop_waiting(&mut self, seat: usize) {
        for append in &mut self.waiting {
            append.seats.retain(|held| *held != seat);
        }
        self.waiting.retain(|append| !append.seats.is_empty());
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

    /// The resident `Q8_0` product of matrix `kind`/`index` over `rows` rows of `input`, into `out`.
    fn product(
        &self,
        stream: &Stream,
        (kind, index): (DFlashMatrix, usize),
        input: Arg<'_>,
        out: Arg<'_>,
        rows: u32,
    ) -> R<()> {
        let (matrix, n, k) = self.matrix(kind, index)?;
        // past the small kernel's rows a product runs on the matrix unit over the rows rounded to half (AMD's drafter)
        if rows > SMALL_PRODUCT_ROWS {
            self.to_half(stream, input, Arg::Ptr(&self.work.half), rows * k)?;
            return self.half_product(stream, (kind, index), Arg::Ptr(&self.work.half), out, rows);
        }
        let c = dk::q8_small_launch_config(k, n, rows).ok_or("the drafter's product launch")?;
        self.kernels.q8_small.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::View(&matrix),
                input,
                out,
                Arg::U32(k),
                Arg::U32(n),
                Arg::U32(rows),
            ],
            Some(stream),
        )?;
        Ok(())
    }

    /// `count` values of `input`, `f32`, into `out` in half precision (round to nearest even).
    fn to_half(&self, stream: &Stream, input: Arg<'_>, out: Arg<'_>, count: u32) -> R<()> {
        let c =
            encoder_flash::convert_launch_config(count).ok_or("the drafter's half rows launch")?;
        self.kernels.to_half.launch(
            c.grid,
            c.block,
            0,
            &[input, out, Arg::U32(count)],
            Some(stream),
        )?;
        Ok(())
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
        let g = q8_gemm_f16::f16_launch_config(k, n, rows)
            .ok_or("the drafter's half product launch")?;
        self.kernels.q8_half.launch(
            g.grid,
            g.block,
            0,
            &[
                Arg::View(&matrix),
                input,
                out,
                Arg::U32(k),
                Arg::U32(n),
                Arg::U32(rows),
            ],
            Some(stream),
        )?;
        Ok(())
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
        (buffer, positions): (&DeviceBuffer, &DeviceBuffer),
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
                Arg::Ptr(&self.cos),
                Arg::Ptr(&self.sin),
                Arg::Ptr(positions),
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
    pub(super) fn capture(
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
        let slot = match self.capture_to {
            CaptureTo::Slot { slot, .. } => slot,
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
        };
        let to = self.slots[slot]
            .capture
            .view(index * self.capture_rows * d * 2, words as usize * 2)
            .map_err(fail)?;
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

    /// **The append items of `segments`** (`(row of the source, rows, seat, first position)`, each inside one block of its
    /// seat), for every layer's keys then values: one item a segment, its arena, its source row, its rows and its physical
    /// position through the seat's table row (`at`, the row's first entry).
    fn items(&self, segments: &[(usize, usize, usize, usize)]) -> R<Vec<u8>> {
        let mut table = Vec::with_capacity(self.shape.layers * 2 * segments.len() * 32);
        for layer in 0..self.shape.layers {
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
        Ok(table)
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

    /// **Where the pass of `rows` rows about to be queued captures** (before its launches): a prompt pass into a free prompt
    /// slot, its append to wait (the oldest waiting append queued first where every slot is taken); any other pass behind
    /// every waiting append, into the narrow capture, or into slot 0 past [`SMALL_PRODUCT_ROWS`] rows. A pass wider than a
    /// capture captures nothing.
    pub(super) fn before_pass(&mut self, stream: &Stream, rows: usize, prompt: bool) -> R<()> {
        if prompt {
            if self.waiting.len() >= self.slots.len() {
                self.queue_oldest(stream)?;
            }
            let slot = (0..self.slots.len())
                .find(|slot| self.waiting.iter().all(|append| append.slot != *slot))
                .ok_or_else(|| refused("no drafter prompt slot is free"))?;
            self.capture_to = CaptureTo::Slot { slot, waits: true };
            return Ok(());
        }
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
    pub(super) fn queue_waiting(&mut self, stream: &Stream) -> R<()> {
        while !self.waiting.is_empty() {
            self.queue_oldest(stream)?;
        }
        Ok(())
    }

    /// Queues the oldest waiting append on `stream`; a refusal forgets the seats of every waiting append.
    fn queue_oldest(&mut self, stream: &Stream) -> R<()> {
        let Some(append) = self.waiting.pop_front() else {
            return Ok(());
        };
        let slot = &self.slots[append.slot];
        let queued = self.queue_append(
            stream,
            (
                CaptureTo::Slot {
                    slot: append.slot,
                    waits: true,
                },
                append.rows as u32,
            ),
            (&slot.positions, &slot.items),
            append.segments,
        );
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
    /// ([`Self::before_pass`]), at the drafter's next use.
    pub(super) fn append(
        &mut self,
        rows: &[StepRow],
        staging: &mut crate::row_staging::RowStaging,
        stream: &Stream,
    ) -> R<()> {
        let m = rows.len();
        if m == 0 || m > self.capture_rows {
            // a pass wider than the capture: its seats' contexts have a gap now
            for row in rows {
                self.contexts.forget(row.slot as usize);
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
        // the extents the runs may take, backed first
        let wanted = self.contexts.blocks_for(
            runs.iter()
                .map(|&(seat, first, rows, _)| (seat, first + rows + DRAFT_BLOCK, first == 0)),
        );
        self.back_blocks(wanted);
        staging.begin(stream).map_err(fail)?;
        let planned: Vec<ContextAppend> = {
            let Self {
                contexts,
                table,
                mirror,
                ..
            } = self;
            contexts.plan_append(&runs, &mut |at, bytes| {
                write_row((table, mirror), Some((&mut *staging, stream)), at, bytes)
            })
        };
        if planned.is_empty() {
            staging.seal(stream).map_err(fail)?;
            return Ok(());
        }
        let capture = self.capture_to;
        let (positions_buffer, items_buffer) = match capture {
            CaptureTo::Slot { slot, waits: true } => {
                (&self.slots[slot].positions, &self.slots[slot].items)
            }
            _ => (&self.work.positions, &self.work.items),
        };
        let positions: Vec<u8> = rows
            .iter()
            .flat_map(|row| row.position.to_le_bytes())
            .collect();
        staging
            .put(
                &view(positions_buffer, 0, positions.len())?,
                &positions,
                stream,
            )
            .map_err(fail)?;
        let segments = Self::segments(
            planned
                .iter()
                .map(|run| (run.row, run.rows, run.mapped.at() / 4, run.first)),
        );
        let items = self.items(&segments)?;
        staging
            .put(&view(items_buffer, 0, items.len())?, &items, stream)
            .map_err(fail)?;
        staging.seal(stream).map_err(fail)?;
        if let CaptureTo::Slot { slot, waits: true } = capture {
            let mut seats: Vec<usize> = planned.iter().map(|run| run.seat).collect();
            seats.dedup();
            self.waiting.push_back(WaitingAppend {
                slot,
                rows: m,
                segments: segments.len(),
                seats,
            });
        } else {
            self.queue_append(
                stream,
                (capture, m as u32),
                (&self.work.positions, &self.work.items),
                segments.len(),
            )?;
        }
        self.contexts.appended(&planned);
        Ok(())
    }

    /// **The launches of an append** of `m` rows captured at `capture`, its positions and its `segments` items in
    /// `positions` and `items`: `fc` over the six taps (on the matrix unit over a slot's half taps, as over the narrow
    /// capture's `f32` rows by their count), `hidden_norm`, and each layer's context key and value products, key norm,
    /// rotary and writes.
    fn queue_append(
        &self,
        stream: &Stream,
        (capture, m): (CaptureTo, u32),
        (positions, items): (&DeviceBuffer, &DeviceBuffer),
        segments: usize,
    ) -> R<()> {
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
                CaptureTo::Slot { slot, .. } => {
                    let input = view(
                        &self.slots[slot].capture,
                        index * self.capture_rows * d * 2,
                        rows * d * 2,
                    )?;
                    self.half_product(stream, matrix, Arg::View(&input), Arg::Ptr(target), m)?;
                }
            }
            if index > 0 {
                self.add(stream, &w.accumulated, &w.part, m * d as u32)?;
            }
        }
        let context_norm = self.vector(DFlashVector::ContextNorm, 0)?;
        self.rms(stream, (&w.accumulated, &w.normed), &context_norm, d, m)?;
        let kv_heads = self.shape.kv_heads as u32;
        for layer in 0..self.shape.layers {
            self.product(
                stream,
                (DFlashMatrix::ContextKey, layer),
                Arg::Ptr(&w.normed),
                Arg::Ptr(&w.key),
                m,
            )?;
            self.product(
                stream,
                (DFlashMatrix::ContextValue, layer),
                Arg::Ptr(&w.normed),
                Arg::Ptr(&w.value),
                m,
            )?;
            let key_norm = self.vector(DFlashVector::KeyNorm, layer)?;
            self.rms(
                stream,
                (&w.key, &w.key_normed),
                &key_norm,
                self.shape.head_dim,
                m * kv_heads,
            )?;
            self.rotate(stream, (&w.key_normed, positions), kv_heads, m)?;
            self.append_layer(stream, layer, (&w.key_normed, &w.value), (items, segments))?;
        }
        Ok(())
    }

    /// **Seat `seat`'s context over its first `positions`** as the card holds it (a test's read, after the card was waited):
    /// every layer's half keys then values, position by position through the seat's table row.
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
        let entry_at = mapped.at() / 4;
        let row = self.shape.kv_width() * 2;
        let mut out = Vec::with_capacity(self.shape.layers * 2 * positions * row);
        for layer in 0..self.shape.layers {
            for arena in [&self.keys[layer], &self.values[layer]] {
                for position in 0..positions {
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

    /// Layer `layer`'s appends of `segments` items (in `items`, every layer's keys then values): its keys from `keys` and its
    /// values from `values`.
    fn append_layer(
        &self,
        stream: &Stream,
        layer: usize,
        (keys, values): (&DeviceBuffer, &DeviceBuffer),
        (items, segments): (&DeviceBuffer, usize),
    ) -> R<()> {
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
                    Arg::U32(((layer * 2 + kind) * segments) as u32),
                ],
                Some(stream),
            )?;
        }
        Ok(())
    }
}

impl super::super::DenseEngine {
    /// **Attaches Gemma 4's drafter** to this engine's Gemma 4 program: every later pass captures its layers and appends its
    /// rows. Refused by name for any other program, a model whose prefill skips layers, a tensor group's rank, and figures that are not the model's. A graph recorded before has no capture in it: the set is
    /// cleared.
    ///
    /// # Errors
    /// The refusals above, or a driver refusal.
    pub(crate) fn attach_gemma4_drafter(&mut self, shape: &DFlashShape, image: &[u8]) -> R<()> {
        if self.group.is_some() {
            return Err(refused(
                "a tensor group of the dense engine carries no drafter",
            ));
        }
        let (seats, rows, window) = (
            self.limits.seats,
            self.limits.max_rows,
            self.limits.max_blocks * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
        );
        let card = self.card.clone();
        let super::super::DenseProgram::Gemma4(gemma) = &mut self.program else {
            return Err(refused(
                "the DFlash drafter is not built for the dense engine's Llama program",
            ));
        };
        if gemma.skip_from < gemma.layers.len() {
            return Err(refused(
                "Gemma 4's drafter drafts beside a model with no shared-key layers",
            ));
        }
        if shape.model_dim != gemma.shape.hidden as usize
            || shape.vocabulary != gemma.shape.vocabulary
            || shape
                .target_layers
                .iter()
                .any(|layer| *layer as usize >= gemma.layers.len())
        {
            return Err(refused(
                "the drafter's width, vocabulary or captured layers are not this model's",
            ));
        }
        gemma.drafter = None;
        let mut drafter = Gemma4Drafter::new(&card, shape, image, (seats, rows, window))?;
        drafter.draw_contexts_on(&card, self.ledger.as_ref())?;
        gemma.drafter = Some(Box::new(drafter));
        self.graph_set.clear();
        Ok(())
    }

    /// **The bytes of `P` Gemma 4's drafter's contexts of the promised seats still want mapped** (`promised`, each seat's
    /// promised positions; the one-pool rule of 2026-12-08, as AMD's `drafter_records_wanted`): zero without a drafter or
    /// with its pool mapped whole.
    #[must_use]
    pub(crate) fn gemma4_drafter_contexts_wanted(&self, promised: &[usize]) -> u64 {
        self.gemma4_drafter()
            .map_or(0, |drafter| drafter.record_bytes_wanted(promised))
    }

    /// **Backs Gemma 4's drafter's contexts of the promised seats now** (at a promise, so no pass maps them): `false` where
    /// the budget refused an extent; `true` without a drafter.
    pub(crate) fn back_gemma4_drafter_contexts(&mut self, promised: &[usize]) -> bool {
        self.gemma4_drafter_mut()
            .is_none_or(|drafter| drafter.back_promised(promised))
    }

    /// The bytes of `P` Gemma 4's drafter's backed context extents no block holds take.
    #[must_use]
    pub(crate) fn gemma4_drafter_spare_bytes(&self) -> u64 {
        self.gemma4_drafter()
            .map_or(0, Gemma4Drafter::spare_context_bytes)
    }

    /// **Gemma 4's drafter's context extents no block holds, given back** (a room road's give): the bytes they held. The
    /// appends still waiting are queued first, so no extent an append will write is counted spare.
    ///
    /// # Errors
    /// A driver refusal of an append queued.
    pub(crate) fn give_back_gemma4_drafter_extents(&mut self) -> R<u64> {
        let bytes = self.gemma4_drafter_spare_bytes();
        if bytes == 0 {
            return Ok(0);
        }
        self.gemma4_drafter_queue_waiting()?;
        Ok(self.gemma4_drafter_mut().map_or(0, |drafter| {
            drafter.give_back_spare_extents() as u64 * drafter.extent_charge()
        }))
    }

    /// **Takes Gemma 4's drafter away**: its captures leave the pass, so the recorded graphs (which name its buffers) go.
    pub(crate) fn detach_gemma4_drafter(&mut self) {
        if let super::super::DenseProgram::Gemma4(gemma) = &mut self.program
            && gemma.drafter.take().is_some()
        {
            self.graph_set.clear();
        }
    }

    /// Gemma 4's drafter, where one is attached.
    pub(crate) fn gemma4_drafter(&self) -> Option<&Gemma4Drafter> {
        match &self.program {
            super::super::DenseProgram::Gemma4(gemma) => gemma.drafter.as_deref(),
            _ => None,
        }
    }

    /// Gemma 4's drafter, to change.
    pub(crate) fn gemma4_drafter_mut(&mut self) -> Option<&mut Gemma4Drafter> {
        match &mut self.program {
            super::super::DenseProgram::Gemma4(gemma) => gemma.drafter.as_deref_mut(),
            _ => None,
        }
    }

    /// **Before a pass of `rows` rows is queued** (`prompt` a prompt chunk's): where its taps are captured, and every
    /// waiting append queued ahead of a pass that is not a prompt's ([`Gemma4Drafter::before_pass`]). Nothing without a
    /// drafter.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn gemma4_drafter_before_pass(&mut self, rows: usize, prompt: bool) -> R<()> {
        let Self {
            program, stream, ..
        } = self;
        let super::super::DenseProgram::Gemma4(gemma) = program else {
            return Ok(());
        };
        match gemma.drafter.as_deref_mut() {
            Some(drafter) => drafter.before_pass(stream, rows, prompt),
            None => Ok(()),
        }
    }

    /// **Queues every append that waits** (a prompt pass's) on the engine's stream: before a draft, and in a test before the
    /// drafter's context is read.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn gemma4_drafter_queue_waiting(&mut self) -> R<()> {
        let Self {
            program, stream, ..
        } = self;
        let super::super::DenseProgram::Gemma4(gemma) = program else {
            return Ok(());
        };
        match gemma.drafter.as_deref_mut() {
            Some(drafter) => drafter.queue_waiting(stream),
            None => Ok(()),
        }
    }

    /// **The drafter's append of the pass just queued** (`rows`, in its order), queued behind it on the engine's stream (a
    /// prompt pass's launches at the drafter's next use), and the seats' steps noted (`chained` a chained pass). Nothing
    /// without a drafter.
    pub(crate) fn gemma4_drafter_follow(&mut self, rows: &[StepRow], chained: bool) -> R<()> {
        let Self {
            program,
            row_staging,
            stream,
            ..
        } = self;
        let super::super::DenseProgram::Gemma4(gemma) = program else {
            return Ok(());
        };
        let Some(drafter) = gemma.drafter.as_deref_mut() else {
            return Ok(());
        };
        let mut seats: Vec<usize> = rows.iter().map(|row| row.slot as usize).collect();
        seats.dedup();
        drafter.contexts.note_steps(&seats, chained);
        // a seat the host's gate held plain for the shared idle passes lets its context go (`DraftContexts::note_pass`)
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for row in rows {
            let seat = row.slot as usize;
            match runs.last_mut() {
                Some((last, count)) if *last == seat => *count += 1,
                _ => runs.push((seat, 1)),
            }
        }
        drafter.contexts.note_pass(&runs, false);
        // a seat that steps expects no draft until a verify's picks name one (`ServedModel::verify_kinds`, read after this
        // pass): a decode or prompt row, a chained row
        for seat in &seats {
            drafter.contexts.expect(*seat, None);
        }
        let staging = row_staging
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let appended = drafter.append(rows, staging, stream);
        if appended.is_err() {
            for seat in &seats {
                drafter.release(*seat);
            }
        }
        appended
    }

    /// **One draft** for `seat` at `position` after `anchor`: up to `want` proposals (at most a block less one), the empty
    /// answer for a seat whose context does not stand at `position` or that the pool cannot map. A draft run before the seat
    /// asked answers it where it stands at that position after that anchor; the others are drafted, in passes of at most
    /// [`DRAFT_REQUESTS`], with every seat a verify named.
    ///
    /// # Errors
    /// No drafter, or a driver refusal.
    pub(crate) fn gemma4_draft(
        &mut self,
        seat: usize,
        position: usize,
        anchor: u32,
        want: usize,
    ) -> R<Vec<u32>> {
        let want = want.clamp(1, DRAFT_BLOCK - 1);
        // the prompt passes' appends are queued before the draft reads their contexts
        self.gemma4_drafter_queue_waiting()?;
        let requests = [(seat, position, anchor)];
        let mut plan = {
            let drafter = self
                .gemma4_drafter_mut()
                .ok_or_else(|| refused("no drafter is attached to this Gemma 4 program"))?;
            // the extents a draft's blocks may take, backed first
            drafter.back_blocks(drafter.contexts.blocks_for_drafts());
            let Gemma4Drafter {
                contexts,
                table,
                mirror,
                ..
            } = drafter;
            contexts.plan_draft(&requests, want, &mut |at, bytes| {
                write_row((table, mirror), None, at, bytes)
            })
        };
        let drafting = std::mem::take(&mut plan.drafting);
        let most = DRAFT_REQUESTS
            .min(self.limits.max_rows / (DRAFT_BLOCK - 1))
            .max(1);
        for pass in drafting.chunks(most) {
            let picked = self.gemma4_draft_pass(pass, want)?;
            self.gemma4_drafter_mut()
                .ok_or_else(|| refused("the drafter left its program"))?
                .contexts
                .drafted(&requests, pass, picked, &mut plan.answers);
        }
        Ok(plan.answers.into_iter().next().unwrap_or_default())
    }

    /// **One draft pass** over `drafting` (`(seat, position, anchor)`, each seat's context standing at its position and its
    /// block mapped): `want` proposals each, in order.
    fn gemma4_draft_pass(
        &mut self,
        drafting: &[(usize, usize, u32)],
        want: usize,
    ) -> R<Vec<Vec<u32>>> {
        let Self {
            program, stream, ..
        } = self;
        let super::super::DenseProgram::Gemma4(gemma) = program else {
            return Err(refused("no Gemma 4 program"));
        };
        let gemma: &mut Gemma4Part = gemma;
        let Some(drafter) = gemma.drafter.as_deref_mut() else {
            return Err(refused("no drafter is attached to this Gemma 4 program"));
        };
        let stream: &Stream = stream;
        let shape = drafter.shape.clone();
        let (d, qw) = (shape.model_dim, shape.query_width());
        let requests = drafting.len();
        let rows = requests * DRAFT_BLOCK;
        let rows32 = rows as u32;
        // each seat's table row (mapped by the plan), its record and its block's segments
        let mut records = Vec::with_capacity(requests * 16);
        let mut runs = Vec::with_capacity(requests);
        for (slot, &(seat, position, _)) in drafting.iter().enumerate() {
            if position + DRAFT_BLOCK > drafter.table_positions {
                return Err(refused("a draft past the drafter's rotary tables"));
            }
            let mapped = {
                let Gemma4Drafter {
                    contexts,
                    table,
                    mirror,
                    ..
                } = &mut *drafter;
                contexts
                    .row(seat, position + 2 * DRAFT_BLOCK, &mut |at, bytes| {
                        write_row((table, mirror), None, at, bytes)
                    })
                    .map_err(fail)?
            };
            let entry_at = mapped.at() / 4;
            for word in [
                entry_at as u32,
                position as u32,
                drafter.contexts.base(seat) as u32,
                0,
            ] {
                records.extend_from_slice(&word.to_le_bytes());
            }
            runs.push((slot * DRAFT_BLOCK, DRAFT_BLOCK, entry_at, position));
        }
        let segments = Gemma4Drafter::segments(runs);
        let items = drafter.items(&segments)?;
        // the rest of the pass reads the program (its word table's gather and head) beside the drafter
        let gemma: &Gemma4Part = gemma;
        let drafter = gemma
            .drafter
            .as_deref()
            .ok_or_else(|| refused("the drafter left its program"))?;
        let w = &drafter.work;
        let ids: Vec<u8> = drafting
            .iter()
            .flat_map(|(_, _, anchor)| {
                std::iter::once(*anchor)
                    .chain(std::iter::repeat_n(shape.mask_token, DRAFT_BLOCK - 1))
                    .flat_map(u32::to_le_bytes)
            })
            .collect();
        let positions: Vec<u8> = drafting
            .iter()
            .flat_map(|(_, position, _)| {
                (0..DRAFT_BLOCK).flat_map(move |offset| ((position + offset) as u32).to_le_bytes())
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
        // the block's raw word rows, through Gemma's gather of the word table the release holds, with no scale
        let vocabulary = gemma.shape.vocabulary;
        gemma.word_rows(&w.ids, &w.hidden, rows32, stream)?;
        let scale = (1.0 / (shape.head_dim as f32).sqrt()).to_bits();
        for (layer, window) in shape.windows.iter().enumerate() {
            let input_norm = drafter.vector(DFlashVector::PreMixerNorm, layer)?;
            let post_norm = drafter.vector(DFlashVector::PreMlpNorm, layer)?;
            let query_norm = drafter.vector(DFlashVector::QueryNorm, layer)?;
            let key_norm = drafter.vector(DFlashVector::KeyNorm, layer)?;
            drafter.rms(stream, (&w.hidden, &w.normed), &input_norm, d, rows32)?;
            for (kind, out) in [
                (DFlashMatrix::Query, &w.query),
                (DFlashMatrix::Key, &w.key),
                (DFlashMatrix::Value, &w.value),
            ] {
                drafter.product(
                    stream,
                    (kind, layer),
                    Arg::Ptr(&w.normed),
                    Arg::Ptr(out),
                    rows32,
                )?;
            }
            drafter.rms(
                stream,
                (&w.query, &w.query_normed),
                &query_norm,
                shape.head_dim,
                rows32 * shape.heads as u32,
            )?;
            drafter.rms(
                stream,
                (&w.key, &w.key_normed),
                &key_norm,
                shape.head_dim,
                rows32 * shape.kv_heads as u32,
            )?;
            drafter.rotate(
                stream,
                (&w.query_normed, &w.positions),
                shape.heads as u32,
                rows32,
            )?;
            drafter.rotate(
                stream,
                (&w.key_normed, &w.positions),
                shape.kv_heads as u32,
                rows32,
            )?;
            drafter.append_layer(
                stream,
                layer,
                (&w.key_normed, &w.value),
                (&w.items, segments.len()),
            )?;
            let c = dk::dflash_paged_attention_launch_config(
                shape.heads as u32,
                DRAFT_BLOCK as u32,
                requests as u32,
            );
            let (causal, radius) = match window {
                Some(radius) => (1, *radius as u32),
                None => (0, 0),
            };
            drafter.kernels.attention.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&w.query_normed),
                    Arg::Ptr(&drafter.keys[layer]),
                    Arg::Ptr(&drafter.values[layer]),
                    Arg::Ptr(&w.attended),
                    Arg::Ptr(&drafter.table),
                    Arg::Ptr(&w.records),
                    Arg::U32(shape.heads as u32),
                    Arg::U32(shape.kv_heads as u32),
                    Arg::U32(DRAFT_BLOCK as u32),
                    Arg::U32(causal),
                    Arg::U32(radius),
                    Arg::U32(scale),
                ],
                Some(stream),
            )?;
            drafter.product(
                stream,
                (DFlashMatrix::Output, layer),
                Arg::Ptr(&w.attended),
                Arg::Ptr(&w.projected),
                rows32,
            )?;
            drafter.add(stream, &w.hidden, &w.projected, rows32 * d as u32)?;
            drafter.rms(stream, (&w.hidden, &w.normed), &post_norm, d, rows32)?;
            drafter.product(
                stream,
                (DFlashMatrix::Gate, layer),
                Arg::Ptr(&w.normed),
                Arg::Ptr(&w.gate),
                rows32,
            )?;
            drafter.product(
                stream,
                (DFlashMatrix::Up, layer),
                Arg::Ptr(&w.normed),
                Arg::Ptr(&w.up),
                rows32,
            )?;
            let n = rows32 * shape.hidden_dim as u32;
            drafter.kernels.silu.launch(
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
            drafter.product(
                stream,
                (DFlashMatrix::Down, layer),
                Arg::Ptr(&w.activated),
                Arg::Ptr(&w.projected),
                rows32,
            )?;
            drafter.add(stream, &w.hidden, &w.projected, rows32 * d as u32)?;
        }
        let _ = qw;
        // the proposal rows of every block side by side, then the drafter's final norm through Gemma's head norm (its
        // quantised rows for the tied head) and the head in launches of at most eight rows
        for slot in 0..requests {
            let from = view(&w.hidden, (slot * DRAFT_BLOCK + 1) * d * 4, want * d * 4)?;
            let to = view(&w.compact, slot * want * d * 4, want * d * 4)?;
            let words = (want * d) as u32;
            drafter.kernels.copy.launch(
                [words.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &[Arg::View(&from), Arg::View(&to), Arg::U32(words)],
                Some(stream),
            )?;
        }
        let read = (requests * want) as u32;
        let output_norm = drafter.vector(DFlashVector::OutputNorm, 0)?;
        gemma.head_rows(
            (Arg::Ptr(&w.compact), Arg::View(&output_norm), shape.epsilon),
            &w.logits,
            read,
            stream,
        )?;
        let k = &gemma.kernels;
        let pick = greedy_pick::launch_config(read).ok_or("the drafter's pick launch")?;
        k.greedy_pick.launch(
            pick.grid,
            pick.block,
            0,
            &[
                Arg::Ptr(&w.logits),
                Arg::Ptr(&w.picks),
                Arg::U32(vocabulary),
            ],
            Some(stream),
        )?;
        stream.synchronize().map_err(fail)?;
        let mut bytes = vec![0_u8; read as usize * PICK_RECORD_BYTES];
        view(&w.picks, 0, bytes.len())?
            .read(&mut bytes)
            .map_err(fail)?;
        let picked: Vec<u32> = bytes
            .as_chunks::<PICK_RECORD_BYTES>()
            .0
            .iter()
            .map(|record| u32::from_le_bytes([record[0], record[1], record[2], record[3]]))
            .collect();
        // a row with no number (a NaN) picks no token: the draft ends before it
        Ok((0..requests)
            .map(|slot| {
                picked
                    .get(slot * want..(slot + 1) * want)
                    .unwrap_or_default()
                    .iter()
                    .copied()
                    .take_while(|token| *token < vocabulary)
                    .collect()
            })
            .collect())
    }
}

/// **A drafter image of Gemma 4 31B's DFlash geometry over a target of `model_dim` and `vocabulary`** (a test's): every
/// matrix's `Q8_0` steps with block scales of 1/128 and pseudo-random codes, every vector's elements one.
#[cfg(test)]
pub(crate) fn test_drafter(model_dim: usize, vocabulary: u32) -> (DFlashShape, Vec<u8>) {
    use tenta_execution_artifact::DFLASH_Q8_STEP_BYTES;
    let shape = DFlashShape {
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
    };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::Driver;
    use crate::emitter::kernels::q8_gemm;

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
    /// of 200 (a row's bits are the same beside other rows).
    ///
    /// **Mutation caught:** a word of another row or column, a step's scale of the neighbouring block, the codes' bias
    /// taken twice, a step stride of another row group.
    #[test]
    #[ignore = "a GPU process: opens card 0"]
    fn the_product_over_the_images_steps_answers_the_tile_major_copys_bits() {
        use tenta_execution_artifact::{DFLASH_Q8_STEP_BYTES, dflash_q8_step_offset};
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
            let run = |steps_layout: bool, rows: usize| -> Vec<u8> {
                let c = q8_gemm_f16::f16_launch_config(k as u32, n as u32, rows as u32).unwrap();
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
                let kernel = if steps_layout { &steps_kernel } else { &tiled };
                kernel.launch(c.grid, c.block, 0, &args, None).unwrap();
                card.synchronize().unwrap();
                let mut bytes = vec![0_u8; rows * n * 4];
                out.view(0, bytes.len()).unwrap().read(&mut bytes).unwrap();
                bytes
            };
            let want = run(false, m);
            let got = run(true, m);
            let differing = want
                .as_chunks::<4>()
                .0
                .iter()
                .zip(got.as_chunks::<4>().0)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(differing, 0, "n {n} k {k} m {m}: outputs whose bits differ");
            assert!(
                want.as_chunks::<4>().0.iter().any(|w| *w != [0; 4]),
                "a product of zeros proves nothing"
            );
            let wide = run(true, 200);
            assert_eq!(
                &wide[..m * n * 4],
                &got[..],
                "a row's bits beside other rows"
            );
        }
    }

    /// **The paged drafter attention answers the host's definition** (`dflash_paged_attention_f16`, ADR-0016 amendment of
    /// 2026-12-07): three seats of one launch at their own positions and context bases, their blocks scattered over the
    /// pool through their table rows, under the sliding layers' causal radius of 2,047 (a seat past the window) and the
    /// full layer's non-causal mask over the context and the block; every output within `2e-5` of an `f64` softmax over
    /// the same half keys and values, and each seat's rows the same bits alone as beside the others.
    #[test]
    #[ignore = "a GPU process: opens card 0"]
    fn the_paged_drafter_attention_answers_the_host_definition() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let t = target_of(&card).unwrap();
        let mut keep = Vec::new();
        let kernel = load_kernel(
            &card,
            e(dk::dflash_paged_attention_f16(t)).unwrap(),
            &mut keep,
        )
        .unwrap();
        let (heads, kv_heads, head, block) = (64usize, 8usize, 128usize, DRAFT_BLOCK);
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
        let run = |chosen: &[usize], causal: bool| -> Vec<f32> {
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
                        Arg::U32(u32::from(causal)),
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
        for causal in [true, false] {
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
                    let (low, high) = if causal {
                        (base.max(q_at.saturating_sub(2_047)), q_at)
                    } else {
                        (base, position + block - 1)
                    };
                    for h in 0..heads {
                        let kv_head = h / (heads / kv_heads);
                        let q = &query[((seat * block + row) * heads + h) * head..][..head];
                        let scores: Vec<f64> = (low..=high)
                            .map(|p| {
                                let k = &keys[physical(seat, p) * kv + kv_head * head..][..head];
                                q.iter()
                                    .zip(k)
                                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                                    .sum::<f64>()
                                    * f64::from(scale)
                            })
                            .collect();
                        let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights: Vec<f64> = scores.iter().map(|s| (s - most).exp()).collect();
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
                                (f64::from(got) - expected).abs() <= 2e-5 + 1e-4 * expected.abs(),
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
