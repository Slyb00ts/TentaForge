// =============================================================================
// File: dspine/pass.rs
// Description: The DSpine drafter's context append and draft pass's backbone on the hybrid Metal engine (TF-P02-104, Apple port slice A3): the captured target features projected into each layer's keys and values and appended to the seat's ring, and a block of 16 rows per seat through the five layers (causal windowed attention over the ring, the SwiGLU MLP, the code bridge after each layer) to the output norm's rows and the last bridge write's state, every seat of a round in one command buffer.
// Example: engine.dspine_draft_rows(&device, &arena, &[(seat, anchor)])?;
// =============================================================================

//! **What the pass computes** is `tenta_reference::dspine::DSpineReferenceDrafter::forward_staged`
//! (the definition, read from the publisher's code; `evidence/TF-P02-104/
//! apple-dspine-port-design-20261109.md`, slice A3):
//!
//! 1. *Context.* For each position a target pass folds, the residual rows after the drafter's
//!    target layers (captured inside the pass, layer after layer) are projected, each by its own
//!    columns of `fc`, summed in target-layer order, RMS-normed by `hidden_norm`, and projected into
//!    each layer's key (normed per head and turned to the position) and value, appended as halves
//!    to the seat's ring.
//! 2. *Block.* `block` rows at the context's end `P .. P + block`: the anchor, then the mask token,
//!    embedded by the target's own table. Each layer: the input norm, the query, key and value
//!    products, the query and key norms per head and the rotary, the block's keys and values
//!    appended to the ring, the causal windowed attention (`dspine_attention_*`), the output
//!    product; the post norm, the gated MLP (W4A4 where the image's MLP is MXFP4); then the code
//!    bridge: the read's row scale (its rms kept), the read product, the code's row scale with each
//!    block's first row the anchor's code (written by the host, `sqrt(C) codebook[anchor]`), the
//!    packed gates, the message, the write product and the write's addition. The output norm ends
//!    the block; the last bridge write's residual rows, rms and packed rows are kept for the head
//!    (slice A4).
//!
//! **One path.** Every product runs in the engine's rows mode (the decode tile at every row count),
//! and every other kernel reads a row, a draft block or a seat of its own: a seat's rows have the
//! same bits drafted alone and beside any other seats (the permanent test
//! `qwen38_27b_stock_dspine_draft_pass_answers_the_reference`). The attention's splits are fixed
//! absolute ranges of logical positions, so a slid ring answers what a whole one does.

use super::*;
use crate::dspine::DSPINE_STASH_ROWS;
use crate::hybrid::dflash::DRAFTER_STASH_PASS_ROWS;
use crate::kernels::DspineAttentionShape;

// **The draft pass's working roles**, in the order `work_buffers` cuts them; a role's slot in a
// pass's set is past the rings.
const IDS: usize = 0;
const TABLE: usize = 1;
const ANCHORS: usize = 2;
const SEATS: usize = 3;
const TARGETS: usize = 4;
const HIDDEN: usize = 5;
pub(super) const SPARE: usize = 6;
const NORMED: usize = 7;
const PROJECTED: usize = 8;
const QUERY: usize = 9;
const QUERY_NORMED: usize = 10;
const KEY: usize = 11;
const KEY_NORMED: usize = 12;
const VALUE: usize = 13;
const ATTENDED: usize = 14;
const PARTIALS: usize = 15;
const GATE: usize = 16;
const UP: usize = 17;
const ACTIVATED: usize = 18;
const SCALED: usize = 19;
const CODE: usize = 20;
const CODED: usize = 21;
pub(super) const PACKED: usize = 22;
const MESSAGE: usize = 23;
const DELTA: usize = 24;
pub(super) const NORMS: usize = 25;
const CODE_NORMS: usize = 26;
const HALF: usize = 27;
/// The head's inputs: each block's proposal rows of the output norm, together.
const COMPACT: usize = 28;
/// The target's head over them, `vocabulary` a row.
const LOGITS: usize = 29;
/// Each proposal row's slices' sixteen best, indices and bits (`dspine_top16_f32`).
pub(super) const TOP_IDS: usize = 30;
pub(super) const TOP_BITS: usize = 31;
/// Each proposal row's sixteen candidates, and their head rows dequantized (`f32`, `model_dim`).
pub(super) const CANDIDATES: usize = 32;
pub(super) const GATHERED: usize = 33;
/// The residual rows after the embedding and after each layer's attention, MLP and bridge, when
/// the state asks for them (tests); a word otherwise.
const TRACE: usize = 34;
pub(super) const WORK_ROLES: usize = 35;

/// **The attention's geometry over `seats` blocks**, rings of `ring` positions.
fn attention_shape(
    shape: &DSpineShape,
    seats: usize,
    ring: usize,
) -> AppleResult<DspineAttentionShape> {
    Ok(DspineAttentionShape {
        heads: narrow(shape.heads, "query heads")?,
        kv_heads: narrow(shape.kv_heads, "key-value heads")?,
        width: narrow(shape.head_dim, "head width")?,
        block: narrow(shape.block_size, "block")?,
        window: narrow(shape.window, "window")?,
        seats: narrow(seats, "seats")?,
        ring: narrow(ring, "ring")?,
    })
}

/// **The draft pass's working buffers**, cut for one block of each of `rings` rings: the list the drafter's charge counts
/// (`crate::dspine::dspine_work_buffer_bytes`), one buffer a role. The block attention's split records are its geometry's
/// (`DspineAttentionShape::partial_bytes`, checked against the list).
pub(super) fn work_buffers(
    device: &MetalDevice,
    shape: &DSpineShape,
    rings: usize,
    ring: usize,
) -> AppleResult<Vec<MetalBuffer>> {
    let bytes = crate::dspine::dspine_work_buffer_bytes(shape, rings);
    if bytes.len() != WORK_ROLES
        || bytes.get(PARTIALS) != Some(&attention_shape(shape, rings, ring)?.partial_bytes())
    {
        return Err(AppleRefusal::OutOfRange);
    }
    bytes
        .iter()
        .map(|bytes| device.allocate((*bytes).max(4)).map_err(AppleRefusal::from))
        .collect()
}

/// **What a draft pass left for the head** (tests), its requests' rows in request order.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DspineRows {
    /// The output norm's rows, `requests x block x model_dim`.
    pub(crate) normed: Vec<f32>,
    /// The last bridge write's pre-write residual rows.
    pub(crate) raw: Vec<f32>,
    /// Their rms, a row each.
    pub(crate) rms: Vec<f32>,
    /// The receiver queries `q` of the last bridge write's packed rows, `rank` a row.
    pub(crate) query: Vec<f32>,
    /// With the trace on: the residual rows after the embedding and after each layer's
    /// attention, MLP and bridge, `(1 + 3 layers) x requests x block x model_dim`.
    pub(crate) trace: Option<Vec<f32>>,
}

/// A slide a write needs first: the seat, its ring, the rows its window moves by and the rows it
/// keeps.
struct Slide {
    seat: usize,
    ring: usize,
    shift: usize,
    kept: usize,
}

/// **A context append planned and not yet run**: the stash's rows the planned passes filled, each
/// row's ring row and position and the seat it belongs to, each seat's end, and the slides first.
#[derive(Default)]
pub(in crate::hybrid) struct PendingAppend {
    /// Stash rows the planned passes filled (a row no run writes stays `u32::MAX` in `targets`).
    pub(in crate::hybrid) rows: usize,
    targets: Vec<u32>,
    positions: Vec<u32>,
    seats: Vec<usize>,
    /// Each seat's logical end of its planned rows, `None` with none planned.
    pub(in crate::hybrid) end: Vec<Option<usize>>,
    slides: Vec<Slide>,
}

impl PendingAppend {
    /// Nothing planned, for `seats` seats.
    pub(in crate::hybrid) fn for_seats(seats: usize) -> Self {
        Self {
            end: vec![None; seats],
            ..Self::default()
        }
    }

    /// Grows the planned rows to `rows`, the new ones writing nothing.
    fn reach(&mut self, rows: usize) {
        if self.targets.len() < rows {
            self.targets.resize(rows, u32::MAX);
            self.positions.resize(rows, 0);
            self.seats.resize(rows, usize::MAX);
        }
        self.rows = self.rows.max(rows);
    }

    /// `seat`'s planned rows and slides do nothing (its ring went back).
    pub(in crate::hybrid) fn drop_seat(&mut self, seat: usize) {
        if let Some(end) = self.end.get_mut(seat) {
            *end = None;
        }
        self.slides.retain(|slide| slide.seat != seat);
        for (row, owner) in self.seats.iter_mut().enumerate() {
            if *owner == seat {
                *owner = usize::MAX;
                self.targets[row] = u32::MAX;
            }
        }
    }
}

impl DspineState {
    /// **Where `seat`'s logical rows `first .. end` land in its ring**, sliding the window first
    /// when they would pass its end: the row of `first` and the slide; `None` when the write is
    /// before the window or wider than the ring.
    fn place(&mut self, seat: usize, first: usize, end: usize) -> Option<(usize, Option<Slide>)> {
        let ring = self.ring_index(seat)?;
        let base = *self.base.get(seat)?;
        if first < base {
            return None;
        }
        if end - base <= self.ring {
            return Some((first - base, None));
        }
        let moved = first.saturating_sub(self.kept).max(base);
        if end - moved > self.ring {
            return None;
        }
        self.base[seat] = moved;
        Some((
            first - moved,
            Some(Slide {
                seat,
                ring,
                shift: moved - base,
                kept: first - moved,
            }),
        ))
    }

    /// The rings, then the stage, out of the state into a pass's set.
    fn take_rings(&mut self) -> AppleResult<Vec<MetalBuffer>> {
        let mut set = std::mem::take(&mut self.keys);
        set.append(&mut self.values);
        set.push(self.stage.take().ok_or(AppleRefusal::OutOfRange)?);
        Ok(set)
    }

    /// Gives the rings, the stage and (when the set holds them) the working buffers back.
    fn return_set(&mut self, mut set: Vec<MetalBuffer>) {
        let layers = self.weights.shape.layers;
        if set.len() >= 2 * layers + 1 + WORK_ROLES {
            self.work = Some(set.split_off(2 * layers + 1));
        } else {
            set.truncate(2 * layers + 1);
        }
        if set.len() == 2 * layers + 1 {
            self.stage = set.pop();
            self.values = set.split_off(layers);
            self.keys = set;
        }
    }
}

/// **Encodes the slides of a pass**: each ring's kept rows of every layer's keys and values moved to
/// its front through the stage, before anything else of the pass reads or writes them.
fn encode_slides<'s>(
    batch: &mut MetalBatch<'s>,
    kernels: &'s KernelSet,
    slides: &[Slide],
    (layers, ring, kv): (usize, usize, usize),
) -> AppleResult<()> {
    let stage_slot = 2 * layers;
    let row_bytes = kv * 2;
    for slide in slides {
        let bytes = slide.kept * row_bytes;
        if bytes == 0 {
            continue;
        }
        let ring_at = slide.ring * ring * row_bytes;
        let source_at = ring_at + slide.shift * row_bytes;
        let words = narrow(bytes / 4, "slide")?;
        for buffer in 0..2 * layers {
            batch.encode(move |set| {
                let ([source], [stage]) = set.slots([buffer], [stage_slot])?;
                kernels.copy_f32(
                    words,
                    MetalView::new(source, source_at, bytes)?,
                    MetalViewMut::new(stage, 0, bytes)?,
                )
            })?;
            batch.encode(move |set| {
                let ([stage], [target]) = set.slots([stage_slot], [buffer])?;
                kernels.copy_f32(
                    words,
                    MetalView::new(stage, 0, bytes)?,
                    MetalViewMut::new(target, ring_at, bytes)?,
                )
            })?;
        }
    }
    Ok(())
}

/// **The context append's buffers**: the rotary table, the ring rows, five rows of the model's
/// width, three of the key-value width and the half copy.
const APPEND_ROLES: usize = 11;

/// **The target's pass scratch role each append role borrows** (the memory contract's C4: the append's rows are lent from
/// the target's pass on one whole device), `None` for a role the drafter keeps of its own. The append runs after the
/// target's pass (`follow_drafter`), when its scratch is back. The model's width is the target's hidden width (the rows are
/// the target's captured residual rows), so its five rows take the target's hidden and feed-forward roles, the ring rows
/// its tokens and the half copy its half copy; the rotary table and the key-value rows are the drafter's own widths, kept.
/// `crate::dspine::DSPINE_APPEND_LENT` is this table's mask, which the drafter's charge reads.
const APPEND_LENDERS: [Option<usize>; APPEND_ROLES] = [
    None,
    Some(crate::hybrid::TOKENS),
    Some(crate::hybrid::HIDDEN),
    Some(crate::hybrid::SPARE),
    Some(crate::hybrid::NORMED),
    Some(crate::hybrid::PROJECTED),
    Some(crate::hybrid::FFN_GATE),
    None,
    None,
    None,
    Some(crate::hybrid::HALF_INPUT),
];

const _: () = {
    let mut role = 0;
    while role < APPEND_ROLES {
        assert!(APPEND_LENDERS[role].is_some() == crate::dspine::DSPINE_APPEND_LENT[role]);
        role += 1;
    }
};

fn words_of(values: impl IntoIterator<Item = u32>) -> Vec<u8> {
    values.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// One product of a drafter matrix in a batch: `$input` rows to `$output`, a fresh half copy of the
/// input when `$convert` (quantized to MXFP4 first where the plane is MXFP4, the W4A4 product).
macro_rules! dspine_product {
    ($this:expr, $batch:expr, $plane:expr, $rows:expr, $input:expr, $output:expr, $half:expr, $convert:expr) => {{
        let plane = $plane;
        if $convert && plane.format == BlockFormat::Mxfp4 {
            $this.qdq_pending.set(true);
        }
        $this.encode_product_view(
            $batch,
            plane.view,
            plane.format,
            (plane.rows, plane.columns, plane.shift),
            $rows,
            $input,
            $output,
            $half,
            $convert,
        )?;
    }};
}

impl HybridEngine {
    /// **Lets the DSpine context follow a pass that just ran**, from the rows it captured into a
    /// buffer of its own (`(seat, first position, rows, first row among the pass's rows)` a run): the
    /// planned appends first, then this one, at once. A context that cannot follow (out of order,
    /// the pool dry, a command that failed) is forgotten, its ring given back; the target is none the
    /// worse.
    pub(in crate::hybrid) fn follow_dspine(
        &mut self,
        device: &MetalDevice,
        runs: &[(usize, usize, usize, usize)],
        captured: MetalBuffer,
    ) {
        let seats: Vec<usize> = runs.iter().map(|run| run.0).collect();
        self.dspine_make_rings_for(device, &seats);
        if self.dspine_append(device, runs, captured).is_err()
            && let Some(state) = self.dspine.as_mut()
        {
            for run in runs {
                state.forget(run.0);
            }
        }
    }

    /// **Lets the DSpine context follow a pass whose rows the stash holds from row `at`**
    /// (TF-P02-104, 2026-11-13): the runs are planned now, every ring row, position and slide fixed
    /// as an append would fix them, and run later, together with the passes planned before and after
    /// them ([`Self::dspine_flush`]). A run that rewrites positions a planned run writes, starts its
    /// context again, or slides a ring a planned run writes is run after them, so a ring row is
    /// written once an append and in order.
    pub(in crate::hybrid) fn follow_dspine_stashed(
        &mut self,
        device: &MetalDevice,
        runs: &[(usize, usize, usize, usize)],
        at: usize,
    ) {
        let seats: Vec<usize> = runs.iter().map(|run| run.0).collect();
        self.dspine_make_rings_for(device, &seats);
        let conflict = self.dspine.as_ref().is_some_and(|state| {
            runs.iter().any(|&(seat, first, count, _)| {
                state
                    .pending
                    .end
                    .get(seat)
                    .copied()
                    .flatten()
                    .is_some_and(|end| {
                        first != end
                            || state.base.get(seat).is_some_and(|base| {
                                (first + count).saturating_sub(*base) > state.ring
                            })
                    })
            })
        });
        if conflict {
            self.dspine_flush(device);
        }
        let rows = runs
            .iter()
            .map(|&(_, _, count, row)| row + count)
            .max()
            .unwrap_or(0);
        let mut pending = match self.dspine.as_mut() {
            Some(state) => std::mem::take(&mut state.pending),
            None => return,
        };
        pending.reach(at + rows);
        let planned = self.dspine_plan(runs, at, &mut pending);
        let Some(state) = self.dspine.as_mut() else {
            return;
        };
        state.pending = pending;
        if planned.is_err() {
            for run in runs {
                state.forget(run.0);
            }
            return;
        }
        if state.pending.rows + DRAFTER_STASH_PASS_ROWS > DSPINE_STASH_ROWS {
            self.dspine_flush(device);
        }
    }

    /// **A prompt pass DSpine passes over** (ABI 48): the planned appends run first, then the pass's
    /// ring bookkeeping moves as an append would move it, nothing captured or appended.
    pub(in crate::hybrid) fn dspine_pass_over(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        first: usize,
        count: usize,
    ) {
        self.dspine_flush(device);
        self.dspine_make_rings_for(device, &[seat]);
        let seats = self.dspine.as_ref().map_or(0, |state| state.held.len());
        let mut scratch = PendingAppend::for_seats(seats);
        scratch.reach(count);
        if self
            .dspine_plan(&[(seat, first, count, 0)], 0, &mut scratch)
            .is_err()
            && let Some(state) = self.dspine.as_mut()
        {
            state.forget(seat);
        }
    }

    /// **The stash row a pass of `count` rows captures into**, or `None` when it captures into a
    /// buffer of its own: a pass of at most [`DRAFTER_STASH_PASS_ROWS`] rows (a decode step of the seats or a
    /// short verify) while a DSpine drafter is attached and the stash holds its rows. The stash is
    /// cut at the first such pass.
    pub(in crate::hybrid) fn dspine_stash_at(
        &mut self,
        device: &MetalDevice,
        count: usize,
    ) -> Option<usize> {
        let state = self.dspine.as_mut()?;
        if count == 0
            || count > DRAFTER_STASH_PASS_ROWS
            || state.pending.rows + count > DSPINE_STASH_ROWS
            || state.stash_off
        {
            return None;
        }
        if state.stash.is_none() {
            // Planned rows live in the stash: a new one would hold none of them.
            if state.pending.rows > 0 {
                return None;
            }
            let shape = &state.weights.shape;
            let bytes = shape.target_layers.len() * DSPINE_STASH_ROWS * shape.model_dim * 4;
            state.stash = Some(device.allocate(bytes.max(4)).ok()?);
        }
        Some(state.pending.rows)
    }

    /// Lends the stash to a pass that captures into it (`None` while another holds it).
    pub(in crate::hybrid) fn dspine_take_stash(&mut self) -> Option<MetalBuffer> {
        self.dspine.as_mut()?.stash.take()
    }

    /// Takes the stash back from the pass that captured into it.
    pub(in crate::hybrid) fn dspine_return_stash(&mut self, stash: MetalBuffer) {
        if let Some(state) = self.dspine.as_mut() {
            state.stash = Some(stash);
        }
    }

    /// **Runs the planned appends** in one command buffer over the stash's rows. With the stash gone
    /// (a pass that held it failed) every seat a planned run writes is forgotten.
    pub(crate) fn dspine_flush(&mut self, device: &MetalDevice) {
        let Some(state) = self.dspine.as_mut() else {
            return;
        };
        if state.pending.rows == 0 {
            return;
        }
        let pending = std::mem::take(&mut state.pending);
        let seats = pending.end.len();
        state.pending.end = vec![None; seats];
        let written: Vec<usize> = (0..seats)
            .filter(|seat| pending.end[*seat].is_some())
            .collect();
        let outcome = match state.stash.take() {
            Some(stash) => {
                let (outcome, stash) = self.dspine_append_encode(
                    device,
                    stash,
                    DSPINE_STASH_ROWS,
                    pending.rows,
                    (&pending.targets, &pending.positions),
                    &pending.slides,
                );
                if let (Some(stash), Some(state)) = (stash, self.dspine.as_mut()) {
                    state.stash = Some(stash);
                }
                outcome
            }
            None => Err(AppleRefusal::OutOfRange),
        };
        if outcome.is_err()
            && let Some(state) = self.dspine.as_mut()
        {
            for seat in written {
                state.forget(seat);
            }
        }
    }

    /// **Appends the context's keys and values for the rows a pass captured into a buffer of its
    /// own**, one command buffer for every run, after the planned appends.
    fn dspine_append(
        &mut self,
        device: &MetalDevice,
        runs: &[(usize, usize, usize, usize)],
        captured: MetalBuffer,
    ) -> AppleResult<()> {
        self.dspine_flush(device);
        let total = runs
            .iter()
            .map(|&(_, _, count, row)| row + count)
            .max()
            .unwrap_or(0);
        if total == 0 {
            return Ok(());
        }
        let seats = self.dspine.as_ref().map_or(0, |state| state.held.len());
        let mut plan = PendingAppend::for_seats(seats);
        plan.reach(total);
        if !self.dspine_plan(runs, 0, &mut plan)? {
            return Ok(());
        }
        self.dspine_append_encode(
            device,
            captured,
            total,
            total,
            (&plan.targets, &plan.positions),
            &plan.slides,
        )
        .0
    }

    /// **Plans `runs` into `plan` at its rows from `at`**: a run continues the context, or rewrites
    /// positions it already holds; a run from zero starts it again; anything else leaves it unknown.
    /// Answers whether any row was placed.
    fn dspine_plan(
        &mut self,
        runs: &[(usize, usize, usize, usize)],
        at: usize,
        plan: &mut PendingAppend,
    ) -> AppleResult<bool> {
        let mut placed_any = false;
        for &(seat, first, count, row) in runs {
            if count == 0 {
                continue;
            }
            let mut positions = Vec::with_capacity(count);
            for offset in 0..count {
                positions.push(narrow(
                    self.rotary_position(seat, first + offset),
                    "position",
                )?);
            }
            let state = self.dspine.as_mut().ok_or(AppleRefusal::OutOfRange)?;
            if first == 0 {
                if let Some(held) = state.held.get_mut(seat) {
                    *held = Some(0);
                }
                if let Some(base) = state.base.get_mut(seat) {
                    *base = 0;
                }
            } else if !state
                .held
                .get(seat)
                .copied()
                .flatten()
                .is_some_and(|now| first <= now)
            {
                state.forget(seat);
                plan.drop_seat(seat);
                continue;
            }
            let Some(ring) = state.take_ring(seat) else {
                // The pool is dry: this seat drafts nothing until its context starts again.
                if let Some(held) = state.held.get_mut(seat) {
                    *held = None;
                }
                continue;
            };
            let Some((physical, slide)) = state.place(seat, first, first + count) else {
                state.forget(seat);
                plan.drop_seat(seat);
                continue;
            };
            plan.slides.extend(slide);
            for (offset, &position) in positions.iter().enumerate() {
                let stash_row = at + row + offset;
                plan.targets[stash_row] =
                    narrow(ring * state.ring + physical + offset, "ring row")?;
                plan.positions[stash_row] = position;
                plan.seats[stash_row] = seat;
            }
            state.held[seat] = Some(first + count);
            if let Some(end) = plan.end.get_mut(seat) {
                *end = Some(first + count);
            }
            placed_any = true;
        }
        Ok(placed_any)
    }

    /// **The context append's device work**: the captured rows (`stride` rows a target layer, the
    /// first `total` of them read) projected into every layer's keys and values and written to
    /// `targets`' ring rows (`u32::MAX` writes nothing) at `positions`, after `slides`. Answers the
    /// outcome and the captured buffer back.
    fn dspine_append_encode(
        &mut self,
        device: &MetalDevice,
        captured: MetalBuffer,
        stride: usize,
        total: usize,
        rows_of: (&[u32], &[u32]),
        slides: &[Slide],
    ) -> (AppleResult<()>, Option<MetalBuffer>) {
        let mut held = Some(captured);
        let outcome = self.dspine_append_device(device, &mut held, stride, total, rows_of, slides);
        (outcome, held)
    }

    #[allow(clippy::too_many_lines)]
    fn dspine_append_device(
        &mut self,
        device: &MetalDevice,
        captured: &mut Option<MetalBuffer>,
        stride: usize,
        total: usize,
        (targets, positions): (&[u32], &[u32]),
        slides: &[Slide],
    ) -> AppleResult<()> {
        if total == 0 || targets.len() < total || positions.len() < total {
            return Ok(());
        }
        let state = self.dspine.as_ref().ok_or(AppleRefusal::OutOfRange)?;
        let shape = state.weights.shape.clone();
        let (layers, ring) = (shape.layers, state.ring);
        let (d, kv) = (shape.model_dim, shape.kv_width());
        let captured_layers = shape.target_layers.len();
        if captured.as_ref().map_or(0, MetalBuffer::byte_len) < captured_layers * stride * d * 4 {
            return Err(AppleRefusal::OutOfRange);
        }
        let rows = narrow(total, "rows")?;
        let kv_heads = narrow(shape.kv_heads, "key-value heads")?;
        let head_dim = narrow(shape.head_dim, "head width")?;
        let rotary = RotaryShape::new(rows, kv_heads, head_dim, head_dim, RotaryPairing::Split)?;
        let table = floats(&rotary.table(shape.rope_base, &positions[..total])?);
        let targets = words_of(targets[..total].to_vec());
        // The append's buffers, kept from the last append where they are wide enough: every
        // kernel below reads only the `total` rows this command buffer writes first, so what an
        // earlier append left past them is never read.
        // the list the drafter's charge counts (`crate::dspine::dspine_append_buffer_bytes`)
        let needs = crate::dspine::dspine_append_buffer_bytes(&shape, total);
        if needs.len() != APPEND_ROLES
            || needs.first() != Some(&table.len())
            || needs.get(1) != Some(&targets.len())
        {
            return Err(AppleRefusal::OutOfRange);
        }
        let kept = self
            .dspine
            .as_mut()
            .ok_or(AppleRefusal::OutOfRange)?
            .append
            .take();
        let mut scratch = self.take_append_buffers(device, kept, &needs)?;
        scratch[0].as_bytes_mut()[..table.len()].copy_from_slice(&table);
        scratch[1].as_bytes_mut()[..targets.len()].copy_from_slice(&targets);
        let rows_mode = std::mem::replace(&mut self.rows_mode, true);
        self.fresh_product_group();
        let state = self.dspine.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        let mut set = match state.take_rings() {
            Ok(set) => set,
            Err(refusal) => {
                self.rows_mode = rows_mode;
                self.give_back_append(scratch);
                return Err(refusal);
            }
        };
        let ring_slots = set.len();
        let slot = |role: usize| ring_slots + role;
        const CAPTURED: usize = 0;
        const POSITIONS: usize = 1;
        const ROWS: usize = 2;
        const INPUT: usize = 3;
        const SUMMED: usize = 4;
        const OTHER: usize = 5;
        const PART: usize = 6;
        const CONTEXT: usize = 7;
        const APPEND_KEY: usize = 8;
        const APPEND_KEY_NORMED: usize = 9;
        const APPEND_VALUE: usize = 10;
        const APPEND_HALF: usize = 11;
        set.push(captured.take().ok_or(AppleRefusal::OutOfRange)?);
        set.append(&mut scratch);
        let outcome = (|| -> AppleResult<()> {
            let this: &Self = self;
            let state = this.dspine.as_deref().ok_or(AppleRefusal::OutOfRange)?;
            let weights = &state.weights;
            let kernels = &this.kernels;
            let width = narrow(d, "width")?;
            let norm_rows = RmsNormShape::new(rows, width, shape.epsilon)?;
            let norm_keys = RmsNormShape::new(rows * kv_heads, head_dim, shape.epsilon)?;
            let summed = ElementwiseShape::new(narrow(d * total, "context")?)?;
            let copy_words = narrow(d * total, "capture")?;
            let kv_u = narrow(kv, "key-value width")?;
            let mut batch = device.batch_with(&mut set, true)?;
            encode_slides(&mut batch, kernels, slides, (layers, ring, kv))?;
            let (mut sum, mut other) = (slot(SUMMED), slot(OTHER));
            for index in 0..captured_layers {
                batch.encode(move |set| {
                    let ([source], [out]) = set.slots([slot(CAPTURED)], [slot(INPUT)])?;
                    let at = index * stride * d * 4;
                    kernels.copy_f32(copy_words, MetalView::new(source, at, total * d * 4)?, out)
                })?;
                let target = if index == 0 { sum } else { slot(PART) };
                dspine_product!(
                    this,
                    &mut batch,
                    weights.matrix(DSpineMatrix::Context, index)?,
                    rows,
                    slot(INPUT),
                    target,
                    slot(APPEND_HALF),
                    true
                );
                if index > 0 {
                    let (left, out) = (sum, other);
                    batch.encode(move |set| {
                        let ([left, right], [out]) = set.slots([left, slot(PART)], [out])?;
                        kernels.residual_add_f32(summed, left, right, out)
                    })?;
                    std::mem::swap(&mut sum, &mut other);
                }
            }
            let context_norm = weights.vector(DSpineVector::ContextNorm, 0)?;
            batch.encode(move |set| {
                let ([input], [out]) = set.slots([sum], [slot(CONTEXT)])?;
                kernels.rms_norm_f32(norm_rows, input, context_norm, out)
            })?;
            for layer in 0..layers {
                for (index, (kind, output)) in [
                    (DSpineMatrix::Key, APPEND_KEY),
                    (DSpineMatrix::Value, APPEND_VALUE),
                ]
                .into_iter()
                .enumerate()
                {
                    dspine_product!(
                        this,
                        &mut batch,
                        weights.matrix(kind, layer)?,
                        rows,
                        slot(CONTEXT),
                        slot(output),
                        slot(APPEND_HALF),
                        index == 0
                    );
                }
                let key_norm = weights.vector(DSpineVector::KeyNorm, layer)?;
                batch.encode(move |set| {
                    let ([input], [out]) =
                        set.slots([slot(APPEND_KEY)], [slot(APPEND_KEY_NORMED)])?;
                    kernels.rms_norm_f32(norm_keys, input, key_norm, out)
                })?;
                batch.encode(move |set| {
                    let ([table], [values]) =
                        set.slots([slot(POSITIONS)], [slot(APPEND_KEY_NORMED)])?;
                    kernels.rotary_f32(rotary, values, table)
                })?;
                batch.encode(move |set| {
                    let ([keys, values, targets], [key_rings, value_rings]) = set.slots(
                        [slot(APPEND_KEY_NORMED), slot(APPEND_VALUE), slot(ROWS)],
                        [layer, layers + layer],
                    )?;
                    kernels.dspine_append_f16(
                        (rows, kv_u),
                        (keys, values),
                        targets,
                        (key_rings, value_rings),
                    )
                })?;
            }
            batch.finish()?;
            Ok(())
        })();
        self.rows_mode = rows_mode;
        // The append's buffers back to the state, past the capture; then the rings.
        let scratch = set.split_off(slot(POSITIONS));
        *captured = set.pop();
        set.truncate(ring_slots);
        if let Some(state) = self.dspine.as_mut() {
            state.return_set(set);
        }
        self.give_back_append(scratch);
        outcome
    }

    /// Tests: **the target's kept scratch of each role DSpine borrows** (the append's [`APPEND_LENDERS`] and the logits),
    /// beside what placement prices that role at for passes of at most `chunk` rows, both in whole pages.
    #[cfg(test)]
    pub(crate) fn dspine_lent_scratch(&self, chunk: u64) -> Vec<(u64, u64)> {
        // the device's own page, the one the kept buffers were allocated in
        let page = crate::ffi::page_bytes() as u64;
        let priced = crate::placement::hybrid_pass_scratch_buffers(
            &self.widths,
            chunk,
            self.pool.window() as u64,
        )
        .unwrap_or_default();
        APPEND_LENDERS
            .iter()
            .flatten()
            .copied()
            .chain([crate::hybrid::LOGITS])
            .map(|role| {
                (
                    self.scratch.kept_role_bytes(role) as u64,
                    crate::seats::paged(priced.get(role).copied().unwrap_or(0) as usize, page),
                )
            })
            .collect()
    }

    /// **The append's buffers for `needs`**: a lent role the target's pass scratch's ([`APPEND_LENDERS`]), an own role
    /// the drafter's kept one where it is wide enough, else cut afresh. A refusal gives back what was taken.
    fn take_append_buffers(
        &mut self,
        device: &MetalDevice,
        kept: Option<Vec<MetalBuffer>>,
        needs: &[usize],
    ) -> AppleResult<Vec<MetalBuffer>> {
        let mut own = kept.unwrap_or_default().into_iter();
        let mut taken = Vec::with_capacity(APPEND_ROLES);
        for (role, &need) in needs.iter().enumerate() {
            let buffer = match APPEND_LENDERS.get(role).copied().flatten() {
                Some(lender) => self.scratch_take(device, lender, need),
                None => match own.next() {
                    Some(buffer) if buffer.byte_len() >= need => Ok(buffer),
                    _ => device.allocate(need.max(4)).map_err(AppleRefusal::from),
                },
            };
            match buffer {
                Ok(buffer) => taken.push(buffer),
                Err(refusal) => {
                    self.give_back_append(taken);
                    return Err(refusal);
                }
            }
        }
        Ok(taken)
    }

    /// **Gives the append's buffers back**: a lent role to the target's pass scratch, the drafter's own to its state.
    fn give_back_append(&mut self, buffers: Vec<MetalBuffer>) {
        let mut own = Vec::new();
        for (role, buffer) in buffers.into_iter().enumerate() {
            match APPEND_LENDERS.get(role).copied().flatten() {
                Some(lender) => self.scratch_keep(lender, buffer),
                None => own.push(buffer),
            }
        }
        if let Some(state) = self.dspine.as_mut() {
            state.append = Some(own);
        }
    }

    /// **The draft pass over every request** `(seat, anchor)`: each seat's block at the end of its
    /// context through every layer, and with `want` nonzero the target's head over each block's
    /// first `want` proposal rows and each such row's slices' sixteen best (slice A4), one command
    /// buffer for all of them; the rows the walk reads stay in the drafter's working buffers
    /// (`dspine_rows` reads them in a test). Answers the pass's device seconds. A seat whose block
    /// cannot be placed is forgotten.
    pub(crate) fn dspine_draft_rows(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        requests: &[(usize, u32)],
        want: usize,
    ) -> AppleResult<f64> {
        // A draft reads the rings: the planned appends run first.
        self.dspine_flush(device);
        let vocabulary = self.widths.vocabulary;
        let hidden = self.widths.hidden;
        let state = self.dspine.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        let shape = state.weights.shape.clone();
        let block = shape.block_size;
        if want >= block
            || requests.is_empty()
            || requests.len() > state.rings
            || requests
                .iter()
                .enumerate()
                .any(|(index, (seat, _))| requests[..index].iter().any(|(other, _)| other == seat))
        {
            return Err(AppleRefusal::NotComputed(format!(
                "a DSpine draft of {} requests over distinct seats, at most {}",
                requests.len(),
                state.rings
            )));
        }
        // Every request is admitted before any ring moves.
        let mut firsts = Vec::with_capacity(requests.len());
        for &(seat, anchor) in requests {
            match (
                state.ring_index(seat),
                state.held.get(seat).copied().flatten(),
            ) {
                (Some(_), Some(first)) if (anchor as usize) < vocabulary => firsts.push(first),
                _ => {
                    return Err(AppleRefusal::NotComputed(
                        "the DSpine drafter does not know this seat's history".to_owned(),
                    ));
                }
            }
        }
        let (n, ring) = (requests.len(), state.ring);
        // Positions are 32-bit words on the device (a ring's rows are, by the attach's bound).
        for first in &firsts {
            narrow(first + block, "position")?;
        }
        let rows_total = n * block;
        let (d, kv) = (shape.model_dim, shape.kv_width());
        let (code, rank, layers) = (shape.code, shape.rank, shape.layers);
        let trace = state.trace;
        let codebook = self
            .dspine
            .as_deref()
            .ok_or(AppleRefusal::OutOfRange)?
            .weights
            .codebook()?;
        // The host's inputs: ids, the anchors' codes and the rotary table.
        let mut ids = Vec::with_capacity(rows_total);
        let mut anchors = Vec::with_capacity(n * code);
        let mut positions = Vec::with_capacity(rows_total);
        for (index, &(seat, anchor)) in requests.iter().enumerate() {
            ids.push(anchor);
            ids.extend(std::iter::repeat_n(shape.mask_token, block - 1));
            anchors.extend(
                tenta_execution_artifact::dspine_walk::anchor_code(codebook, code, anchor)
                    .map_err(|error| malformed(error.to_string()))?,
            );
            for row in 0..block {
                positions.push(narrow(
                    self.rotary_position(seat, firsts[index] + row),
                    "position",
                )?);
            }
        }
        let rows = narrow(rows_total, "rows")?;
        let heads = narrow(shape.heads, "query heads")?;
        let kv_heads = narrow(shape.kv_heads, "key-value heads")?;
        let head_dim = narrow(shape.head_dim, "head width")?;
        let query_rotary = RotaryShape::new(rows, heads, head_dim, head_dim, RotaryPairing::Split)?;
        let key_rotary =
            RotaryShape::new(rows, kv_heads, head_dim, head_dim, RotaryPairing::Split)?;
        let table = floats(&query_rotary.table(shape.rope_base, &positions)?);
        let attention = attention_shape(&shape, n, ring)?;
        let embedding_format = format_of(self.plan.embedding_kind)?;
        let gather = GatherShape::new(
            embedding_format,
            narrow(vocabulary, "vocabulary")?,
            narrow(hidden, "width")?,
            rows,
        )?
        .with_group_shift(self.embedding_group_shift)?;
        let embedding_offset = self.weights_base
            + usize::try_from(self.plan.embedding_offset).map_err(|_| AppleRefusal::OutOfRange)?;
        let embedding = arena.view(embedding_offset, gather.table_bytes())?;
        // **The head's logits are the target's** (the memory contract's C4): the proposal rows' logits are written and
        // read inside this pass alone, so it borrows the target pass's kept logits (its widest answer, at least the pool's
        // proposal rows) and gives them back after, instead of holding a buffer of its own. Taken once every request is
        // admitted; a refusal after it drops it, and the target's next pass cuts it again.
        let lent_logits = if want > 0 {
            Some(self.scratch_take(
                device,
                crate::hybrid::LOGITS,
                requests.len() * want * vocabulary * 4,
            )?)
        } else {
            None
        };
        // **Where each block lands**, its ring slid first where it must: from here a refusal
        // forgets every request's seat, since a ring may have moved without its slide.
        let state = self.dspine.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        let mut slides = Vec::new();
        let mut seat_records = Vec::with_capacity(n * 4);
        let mut targets = Vec::with_capacity(rows_total);
        let mut placed_all = true;
        for (&(seat, _), &first) in requests.iter().zip(&firsts) {
            let (Some((physical, slide)), Some(ring_index)) = (
                state.place(seat, first, first + block),
                state.ring_index(seat),
            ) else {
                placed_all = false;
                break;
            };
            slides.extend(slide);
            // Every word fits: the ring's rows by the attach's bound, positions by the check above.
            let origin = (ring_index * ring) as u32;
            seat_records.extend([origin, first as u32, state.base[seat] as u32, 0]);
            targets.extend((0..block).map(|row| origin + (physical + row) as u32));
        }
        let work = if placed_all { state.work.take() } else { None };
        let set = match work.map(|work| (state.take_rings(), work)) {
            Some((Ok(set), work)) => Some((set, work)),
            Some((Err(_), work)) => {
                state.work = Some(work);
                None
            }
            None => None,
        };
        let Some((mut set, work)) = set else {
            for (seat, _) in requests {
                state.forget(*seat);
            }
            return Err(AppleRefusal::NotComputed(
                "the DSpine ring cannot hold the block".to_owned(),
            ));
        };
        let rows_mode = std::mem::replace(&mut self.rows_mode, true);
        self.fresh_product_group();
        let ring_slots = set.len();
        set.extend(work);
        let slot = |role: usize| ring_slots + role;
        // the work list's own logits are a word: the lent buffer takes the role for the pass
        let own_logits = lent_logits.map(|lent| std::mem::replace(&mut set[slot(LOGITS)], lent));
        for (role, bytes) in [
            (IDS, words_of(ids)),
            (TABLE, table),
            (ANCHORS, floats(&anchors)),
            (SEATS, words_of(seat_records)),
            (TARGETS, words_of(targets)),
        ] {
            set[slot(role)].as_bytes_mut()[..bytes.len()].copy_from_slice(&bytes);
        }
        let mut raw_role = SPARE;
        let outcome = (|| -> AppleResult<f64> {
            let this: &Self = self;
            let state = this.dspine.as_deref().ok_or(AppleRefusal::OutOfRange)?;
            let weights = &state.weights;
            let kernels = &this.kernels;
            let width = narrow(d, "width")?;
            let epsilon = shape.epsilon;
            let bridge_epsilon = shape.bridge_epsilon;
            let norm_rows = RmsNormShape::new(rows, width, epsilon)?;
            let norm_query = RmsNormShape::new(rows * heads, head_dim, epsilon)?;
            let norm_key = RmsNormShape::new(rows * kv_heads, head_dim, epsilon)?;
            let residual = ElementwiseShape::new(narrow(d * rows_total, "residual")?)?;
            let activation = ElementwiseShape::new(narrow(shape.hidden_dim * rows_total, "mlp")?)?;
            let (block_u, kv_u) = (narrow(block, "block")?, narrow(kv, "key-value width")?);
            let (code_u, rank_u) = (narrow(code, "code")?, narrow(rank, "rank")?);
            let stage_words = narrow(rows_total * d, "trace")?;
            let stage_bytes = rows_total * d * 4;
            // The residual rows in `$from` copied to the trace's stage `$stage`, with the trace on.
            macro_rules! traced {
                ($batch:expr, $from:expr, $stage:expr) => {
                    if trace {
                        let (from, stage) = ($from, $stage);
                        $batch.encode(move |set| {
                            let ([source], [out]) = set.slots([from], [slot(TRACE)])?;
                            kernels.copy_f32(
                                stage_words,
                                source,
                                MetalViewMut::new(out, stage * stage_bytes, stage_bytes)?,
                            )
                        })?;
                    }
                };
            }
            let mut batch = device.batch_with(&mut set, true)?;
            encode_slides(&mut batch, kernels, &slides, (layers, ring, kv))?;
            let (mut hidden_slot, mut spare_slot) = (slot(HIDDEN), slot(SPARE));
            batch.encode(move |set| {
                let ([tokens], [out]) = set.slots([slot(IDS)], [hidden_slot])?;
                kernels.gather_rows_f32(gather, embedding, tokens, out)
            })?;
            traced!(batch, hidden_slot, 0);
            let first_norm = weights.vector(DSpineVector::InputNorm, 0)?;
            batch.encode(move |set| {
                let ([input], [out]) = set.slots([hidden_slot], [slot(NORMED)])?;
                kernels.rms_norm_f32(norm_rows, input, first_norm, out)
            })?;
            let gate_bias = weights.vector(DSpineVector::GateBias, 0)?;
            for layer in 0..layers {
                // The attention.
                for (index, (kind, output)) in [
                    (DSpineMatrix::Query, QUERY),
                    (DSpineMatrix::Key, KEY),
                    (DSpineMatrix::Value, VALUE),
                ]
                .into_iter()
                .enumerate()
                {
                    dspine_product!(
                        this,
                        &mut batch,
                        weights.matrix(kind, layer)?,
                        rows,
                        slot(NORMED),
                        slot(output),
                        slot(HALF),
                        index == 0
                    );
                }
                let query_norm = weights.vector(DSpineVector::QueryNorm, layer)?;
                let key_norm = weights.vector(DSpineVector::KeyNorm, layer)?;
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([slot(QUERY)], [slot(QUERY_NORMED)])?;
                    kernels.rms_norm_f32(norm_query, input, query_norm, out)
                })?;
                batch.encode_unordered(move |set| {
                    let ([input], [out]) = set.slots([slot(KEY)], [slot(KEY_NORMED)])?;
                    kernels.rms_norm_f32(norm_key, input, key_norm, out)
                })?;
                batch.encode(move |set| {
                    let ([table], [values]) = set.slots([slot(TABLE)], [slot(QUERY_NORMED)])?;
                    kernels.rotary_f32(query_rotary, values, table)
                })?;
                batch.encode_unordered(move |set| {
                    let ([table], [values]) = set.slots([slot(TABLE)], [slot(KEY_NORMED)])?;
                    kernels.rotary_f32(key_rotary, values, table)
                })?;
                batch.encode(move |set| {
                    let ([keys, values, targets], [key_rings, value_rings]) = set.slots(
                        [slot(KEY_NORMED), slot(VALUE), slot(TARGETS)],
                        [layer, layers + layer],
                    )?;
                    kernels.dspine_append_f16(
                        (rows, kv_u),
                        (keys, values),
                        targets,
                        (key_rings, value_rings),
                    )
                })?;
                batch.encode(move |set| {
                    let ([seats, query, keys, values], [partials]) = set.slots(
                        [slot(SEATS), slot(QUERY_NORMED), layer, layers + layer],
                        [slot(PARTIALS)],
                    )?;
                    kernels.dspine_attention_partials_f16(
                        attention,
                        seats,
                        query,
                        (keys, values),
                        partials,
                    )
                })?;
                batch.encode(move |set| {
                    let ([seats, partials], [out]) =
                        set.slots([slot(SEATS), slot(PARTIALS)], [slot(ATTENDED)])?;
                    kernels.dspine_attention_combine_f32(attention, seats, partials, out)
                })?;
                dspine_product!(
                    this,
                    &mut batch,
                    weights.matrix(DSpineMatrix::Output, layer)?,
                    rows,
                    slot(ATTENDED),
                    slot(PROJECTED),
                    slot(HALF),
                    true
                );
                let (left, out) = (hidden_slot, spare_slot);
                batch.encode(move |set| {
                    let ([left, right], [out]) = set.slots([left, slot(PROJECTED)], [out])?;
                    kernels.residual_add_f32(residual, left, right, out)
                })?;
                std::mem::swap(&mut hidden_slot, &mut spare_slot);
                traced!(batch, hidden_slot, 1 + 3 * layer);
                // The MLP.
                let post_norm = weights.vector(DSpineVector::PostAttentionNorm, layer)?;
                let input = hidden_slot;
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([input], [slot(NORMED)])?;
                    kernels.rms_norm_f32(norm_rows, input, post_norm, out)
                })?;
                for (index, (kind, output)) in [(DSpineMatrix::Gate, GATE), (DSpineMatrix::Up, UP)]
                    .into_iter()
                    .enumerate()
                {
                    dspine_product!(
                        this,
                        &mut batch,
                        weights.matrix(kind, layer)?,
                        rows,
                        slot(NORMED),
                        slot(output),
                        slot(HALF),
                        index == 0
                    );
                }
                batch.encode(move |set| {
                    let ([gate, up], [out]) =
                        set.slots([slot(GATE), slot(UP)], [slot(ACTIVATED)])?;
                    kernels.gated_silu_f32(activation, gate, up, out)
                })?;
                dspine_product!(
                    this,
                    &mut batch,
                    weights.matrix(DSpineMatrix::Down, layer)?,
                    rows,
                    slot(ACTIVATED),
                    slot(PROJECTED),
                    slot(HALF),
                    true
                );
                let (left, out) = (hidden_slot, spare_slot);
                batch.encode(move |set| {
                    let ([left, right], [out]) = set.slots([left, slot(PROJECTED)], [out])?;
                    kernels.residual_add_f32(residual, left, right, out)
                })?;
                std::mem::swap(&mut hidden_slot, &mut spare_slot);
                traced!(batch, hidden_slot, 2 + 3 * layer);
                // The code bridge: the read's row scale (its rms kept), the read, the code (each
                // block's first row the anchor's), the packed gates, the message, the write.
                let input = hidden_slot;
                batch.encode(move |set| {
                    let ([input, anchors], [out, norms]) =
                        set.slots([input, slot(ANCHORS)], [slot(SCALED), slot(NORMS)])?;
                    kernels.dspine_row_scale_f32(
                        (rows, width, 0),
                        (1.0 / width as f32, bridge_epsilon, 1.0),
                        input,
                        anchors,
                        out,
                        norms,
                    )
                })?;
                dspine_product!(
                    this,
                    &mut batch,
                    weights.matrix(DSpineMatrix::Read, layer)?,
                    rows,
                    slot(SCALED),
                    slot(CODE),
                    slot(HALF),
                    true
                );
                batch.encode(move |set| {
                    let ([input, anchors], [out, norms]) =
                        set.slots([slot(CODE), slot(ANCHORS)], [slot(CODED), slot(CODE_NORMS)])?;
                    kernels.dspine_row_scale_f32(
                        (rows, code_u, block_u),
                        (1.0, bridge_epsilon, (code_u as f32).sqrt()),
                        input,
                        anchors,
                        out,
                        norms,
                    )
                })?;
                dspine_product!(
                    this,
                    &mut batch,
                    weights.matrix(DSpineMatrix::Packed, 0)?,
                    rows,
                    slot(CODED),
                    slot(PACKED),
                    slot(HALF),
                    true
                );
                batch.encode(move |set| {
                    let ([packed], [out]) = set.slots([slot(PACKED)], [slot(MESSAGE)])?;
                    kernels.dspine_message_f32((rows, rank_u, block_u), packed, gate_bias, out)
                })?;
                dspine_product!(
                    this,
                    &mut batch,
                    weights.matrix(DSpineMatrix::Write, layer)?,
                    rows,
                    slot(MESSAGE),
                    slot(DELTA),
                    slot(HALF),
                    true
                );
                let (raw, out) = (hidden_slot, spare_slot);
                batch.encode(move |set| {
                    let ([raw, delta, norms], [out]) =
                        set.slots([raw, slot(DELTA), slot(NORMS)], [out])?;
                    kernels.dspine_finish_f32((rows, width, block_u), (raw, delta, norms), out)
                })?;
                std::mem::swap(&mut hidden_slot, &mut spare_slot);
                traced!(batch, hidden_slot, 3 + 3 * layer);
                let next = if layer + 1 < layers {
                    weights.vector(DSpineVector::InputNorm, layer + 1)?
                } else {
                    weights.vector(DSpineVector::OutputNorm, 0)?
                };
                let input = hidden_slot;
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([input], [slot(NORMED)])?;
                    kernels.rms_norm_f32(norm_rows, input, next, out)
                })?;
            }
            // The last bridge write's pre-write rows are where its addition read them.
            raw_role = spare_slot - ring_slots;
            // **The head** (slice A4): each block's first `want` proposal rows together, the
            // target's own head over them in rows mode (a row's logits are the same bits alone and
            // in any batch), and each row's slices' sixteen best on the device.
            if want > 0 {
                let compact = narrow(n * want, "proposal rows")?;
                let words = narrow(want * d, "proposal rows")?;
                for index in 0..n {
                    let (from, to) = ((index * block + 1) * d * 4, index * want * d * 4);
                    batch.encode(move |set| {
                        let ([source], [target]) = set.slots([slot(NORMED)], [slot(COMPACT)])?;
                        kernels.copy_f32(
                            words,
                            MetalView::new(source, from, want * d * 4)?,
                            MetalViewMut::new(target, to, want * d * 4)?,
                        )
                    })?;
                }
                this.encode_product(
                    &mut batch,
                    (arena, crate::engine::LayerSource::Arena),
                    this.plan.head,
                    vocabulary,
                    compact,
                    slot(COMPACT),
                    slot(LOGITS),
                    slot(HALF),
                    true,
                )?;
                let width = narrow(vocabulary, "vocabulary")?;
                batch.encode(move |set| {
                    let ([logits], [ids, bits]) =
                        set.slots([slot(LOGITS)], [slot(TOP_IDS), slot(TOP_BITS)])?;
                    kernels.dspine_top16_f32((compact, width), logits, ids, bits)
                })?;
            }
            Ok(batch.finish()?.gpu_seconds)
        })();
        self.rows_mode = rows_mode;
        if let Some(state) = self.dspine.as_mut() {
            state.return_set(set);
            state.raw_role = raw_role;
            if outcome.is_err() {
                for (seat, _) in requests {
                    state.forget(*seat);
                }
            }
        }
        // the lent logits go back to the target's scratch, the work list's word to its role
        if let Some(own) = own_logits {
            let lent = self
                .dspine
                .as_mut()
                .and_then(|state| state.work.as_mut())
                .map(|work| std::mem::replace(&mut work[LOGITS], own));
            if let Some(lent) = lent {
                self.scratch_keep(crate::hybrid::LOGITS, lent);
            }
        }
        outcome
    }

    /// **Turns the trace of the next draft passes on or off** (tests): the residual rows after the
    /// embedding and after each layer's attention, MLP and bridge are copied out.
    #[cfg(test)]
    pub(crate) fn dspine_trace(&mut self, device: &MetalDevice, on: bool) -> AppleResult<()> {
        let state = self.dspine.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        let shape = &state.weights.shape;
        let bytes = if on {
            (1 + 3 * shape.layers) * state.rings * shape.block_size * shape.model_dim * 4
        } else {
            4
        };
        let work = state.work.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        work[TRACE] = device.allocate(bytes)?;
        state.trace = on;
        Ok(())
    }

    /// **The rows the last draft pass of `requests` requests left** (tests).
    #[cfg(test)]
    pub(crate) fn dspine_rows(&self, requests: usize) -> AppleResult<DspineRows> {
        let state = self.dspine.as_deref().ok_or(AppleRefusal::OutOfRange)?;
        let work = state.work.as_ref().ok_or(AppleRefusal::OutOfRange)?;
        let shape = &state.weights.shape;
        let rows = requests * shape.block_size;
        let (d, rank) = (shape.model_dim, shape.rank);
        let read = |role: usize, count: usize| -> Vec<f32> {
            work[role].as_bytes()[..count * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect()
        };
        let packed = read(PACKED, rows * 3 * rank);
        Ok(DspineRows {
            normed: read(NORMED, rows * d),
            raw: read(state.raw_role, rows * d),
            rms: read(NORMS, rows),
            query: packed
                .chunks_exact(3 * rank)
                .flat_map(|row| row[..rank].iter().copied())
                .collect(),
            trace: state
                .trace
                .then(|| read(TRACE, (1 + 3 * shape.layers) * rows * d)),
        })
    }

    /// The rows DSpine's planned appends hold, not yet run (tests).
    #[cfg(test)]
    pub(crate) fn dspine_planned_rows(&self) -> usize {
        self.dspine.as_ref().map_or(0, |state| state.pending.rows)
    }

    /// **Every append runs at once, as before the stash** (tests: the planned appends' equality
    /// test drafts both ways).
    #[cfg(test)]
    pub(crate) fn dspine_stash_off(&mut self, off: bool) {
        if let Some(state) = self.dspine.as_mut() {
            state.stash_off = off;
        }
    }

    /// **Plans an append of `count` positions of `seat` from `first` through the stash** (tests), as a
    /// short target pass would leave them: `features` laid out as [`Self::dspine_feed`] reads them.
    /// Refused when the stash cannot hold them.
    #[cfg(test)]
    pub(crate) fn dspine_feed_stashed(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        first: usize,
        features: &[f32],
        count: usize,
    ) -> AppleResult<()> {
        let (layers, d) = {
            let state = self.dspine.as_deref().ok_or(AppleRefusal::OutOfRange)?;
            (
                state.weights.shape.target_layers.len(),
                state.weights.shape.model_dim,
            )
        };
        if features.len() != count * layers * d {
            return Err(malformed("features of another width".to_owned()));
        }
        let at = self
            .dspine_stash_at(device, count)
            .ok_or(AppleRefusal::OutOfRange)?;
        let mut stash = self.dspine_take_stash().ok_or(AppleRefusal::OutOfRange)?;
        {
            let bytes = stash.as_bytes_mut();
            for layer in 0..layers {
                for position in 0..count {
                    let from = (position * layers + layer) * d;
                    let to = ((layer * DSPINE_STASH_ROWS) + at + position) * d * 4;
                    for (index, value) in features[from..from + d].iter().enumerate() {
                        bytes[to + index * 4..to + index * 4 + 4]
                            .copy_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
        self.dspine_return_stash(stash);
        self.follow_dspine_stashed(device, &[(seat, first, count, 0)], at);
        Ok(())
    }

    /// **Appends `count` positions' features from `first` to `seat`'s context** (tests: the host
    /// hands it what a target pass would capture), `features` position after position, the target
    /// layers side by side, as the reference and the feature dump lay them.
    #[cfg(test)]
    pub(crate) fn dspine_feed(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        first: usize,
        features: &[f32],
        count: usize,
    ) -> AppleResult<()> {
        let (layers, d) = {
            let state = self.dspine.as_deref().ok_or(AppleRefusal::OutOfRange)?;
            (
                state.weights.shape.target_layers.len(),
                state.weights.shape.model_dim,
            )
        };
        if features.len() != count * layers * d {
            return Err(malformed("features of another width".to_owned()));
        }
        // The capture's layout: layer after layer, each `count x model_dim`.
        let mut captured = Vec::with_capacity(features.len());
        for layer in 0..layers {
            for position in 0..count {
                let at = (position * layers + layer) * d;
                captured.extend_from_slice(&features[at..at + d]);
            }
        }
        let captured = uploaded(device, &floats(&captured))?;
        self.dspine_make_rings_for(device, &[seat]);
        self.dspine_append(device, &[(seat, first, count, 0)], captured)
    }
}
