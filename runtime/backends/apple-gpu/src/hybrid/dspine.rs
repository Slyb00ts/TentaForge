// =============================================================================
// File: dspine.rs
// Description: The DSpine drafter on the hybrid Metal engine (TF-P02-104, Apple port slices A2 and A3): its resident image read in place from the sealed drafter arena (Q8_0 and MXFP4 steps, f32 vectors, the BF16 codebook as the host part), the walk's two host tables (TSV, TG) built at attach through the engine's own products beside the target's head, a pool of rings of the context's keys and values, (module `pass`) the context's append and the draft pass, and (module `head`, slice A4) the candidates, their base logits, the walk and the draft word's answer.
// Example: engine.attach_dspine_image(&device, &arena, DflashImage::Shared(&drafter, image), &shape)?;
// =============================================================================

//! **What the tables are** (`evidence/TF-P02-104/apple-dspine-port-design-20261109.md`, section
//! A.5; the AMD drafter's `build_walk_tables`, the walk itself is the shared
//! `tenta_execution_artifact::dspine_walk`):
//!
//! - `TSV[v] = bf16([G_p; A] · sqrt(C) codebook[v])`, `[vocabulary, 2 rank]`: the drafter's packed
//!   product over every token's code, by the rows `rank .. 3 rank` of the packed plane (a suffix of
//!   whole 32-row groups, so the view is the plane's own bytes). The decode tile gives a row the
//!   same bits at any token count and any row offset, so `TSV[anchor]` is the row the draft pass's
//!   packed product answers for the anchor's code (the device test holds it bit for bit).
//! - `TG[v] = bf16(E[v] · (w ⊙ W_4[:, j]))`, `[vocabulary, rank]`: the **target's own head** `E` (on
//!   the stock Q4_K_M file a `Q6_K` plane, dequantized as the head product dequantizes it) over the
//!   `rank` columns of the last bridge write times the output norm's weights. The write's columns are
//!   its product over the rank's unit rows, as the draft pass's write product sees its weights.
//!
//! **One path.** Every product runs in the engine's rows mode (the decode tile at every row count),
//! whose rows are the same bits alone and in any batch; the tables are a function of the drafter's
//! image and the target's head alone, built once at attach and read by the host walk.

use std::time::Instant;

use super::dflash::{DflashImage, WeightStore};
use super::*;
use crate::dspine::{DSPINE_KEPT_POSITIONS, DSPINE_RING_POSITIONS, dspine_pool_rings};
use tenta_execution_artifact::dspine_walk::{WalkTables, anchor_code, bf16};
use tenta_execution_artifact::{
    DSpineEncoding, DSpineLayout, DSpineMatrix, DSpineShape, DSpineTable, DSpineVector,
    INTERLEAVE_ROWS, dspine_walk::WALK_CANDIDATES,
};

/// Codes one product of the sender table's build carries.
const SENDER_CHUNK: usize = 2048;
/// Score-table columns one product of the target's head carries: its logits of the whole
/// vocabulary for this many rows, about 64 MB, stay well inside the drafter's allowance.
const SCORE_CHUNK: usize = 64;

/// The drafter's resident image on the device, its shape and its host part.
pub(crate) struct DspineWeights {
    store: WeightStore,
    shape: DSpineShape,
    layout: DSpineLayout,
    /// The codebook, `BF16 [vocabulary, code]`, when the image was copied; `None` when it is read in
    /// place from the sealed drafter arena the store holds.
    codebook: Option<Vec<u8>>,
    /// `G_q`'s bias, `f32 [rank]`, for the walk.
    gate_bias: Vec<f32>,
    /// The output norm's weights, `f32 [model_dim]`, for the score table.
    output_norm: Vec<f32>,
}

/// A matrix of the image as a product reads it.
pub(crate) struct DspineProduct<'w> {
    pub(crate) view: MetalView<'w>,
    pub(crate) format: BlockFormat,
    pub(crate) rows: u32,
    pub(crate) columns: u32,
    pub(crate) shift: u32,
}

/// The interleave shift of every image matrix: rows held together in groups of
/// [`INTERLEAVE_ROWS`].
const IMAGE_SHIFT: u32 = INTERLEAVE_ROWS.trailing_zeros();

fn little_floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

impl DspineWeights {
    /// **Reads the drafter's image**: in place from a sealed arena that is one buffer (the card part
    /// and the codebook both), copied otherwise; the vectors the host reads are read here. Refuses a
    /// shape this target or these products cannot serve.
    pub(crate) fn from_image(
        device: &MetalDevice,
        widths: &Widths,
        source: DflashImage<'_>,
        declared: &DSpineShape,
    ) -> AppleResult<Self> {
        let image: &[u8] = match &source {
            DflashImage::Bytes(bytes) => bytes,
            DflashImage::Shared(arena, (offset, length)) => arena
                .bytes(*offset as u64, *length as u64)
                .ok_or(AppleRefusal::OutOfRange)?,
        };
        let layout = DSpineLayout::of(declared).map_err(|error| malformed(error.to_string()))?;
        if declared.top_k != WALK_CANDIDATES {
            return Err(AppleRefusal::NotComputed(
                "the Metal DSpine walk scores sixteen candidates".to_owned(),
            ));
        }
        if declared.model_dim != widths.hidden
            || declared.vocabulary as usize != widths.vocabulary
            || declared.kv_width() > 4096
            || declared.head_dim > 256
            || declared.block_size < 2
            || declared.block_size > 32
        {
            return Err(malformed(
                "the DSpine image was cut for another model shape".to_owned(),
            ));
        }
        if image.len() < layout.total_bytes() {
            return Err(malformed(format!(
                "the DSpine image holds {} bytes and its layout needs {}",
                image.len(),
                layout.total_bytes()
            )));
        }
        let vector = |kind, index| -> AppleResult<Vec<f32>> {
            let placed = layout
                .placed_vector(kind, index)
                .map_err(|error| malformed(error.to_string()))?;
            image
                .get(placed.offset..placed.offset + placed.elements * 4)
                .map(little_floats)
                .ok_or(AppleRefusal::OutOfRange)
        };
        let gate_bias = vector(DSpineVector::GateBias, 0)?;
        let output_norm = vector(DSpineVector::OutputNorm, 0)?;
        let table = layout
            .placed_table(DSpineTable::Codebook)
            .map_err(|error| malformed(error.to_string()))?;
        let bytes = layout.device_bytes();
        // The sealed arena is read in place when it is one buffer and the image starts on a word;
        // anything else is copied, as an image of bytes always is.
        let (store, codebook) = match source {
            DflashImage::Shared(arena, (offset, _))
                if arena.stream().is_none() && offset.is_multiple_of(4) =>
            {
                (
                    WeightStore::Shared {
                        arena: std::sync::Arc::clone(arena),
                        base: offset,
                    },
                    None,
                )
            }
            _ => {
                let mut buffer =
                    device.allocate_as(crate::device::HeldAs::Weights, bytes.max(4))?;
                buffer.as_bytes_mut()[..bytes].copy_from_slice(&image[..bytes]);
                let codebook = image
                    .get(table.offset..table.offset + table.bytes())
                    .map(<[u8]>::to_vec)
                    .ok_or(AppleRefusal::OutOfRange)?;
                (WeightStore::Owned(buffer), Some(codebook))
            }
        };
        Ok(Self {
            store,
            shape: declared.clone(),
            layout,
            codebook,
            gate_bias,
            output_norm,
        })
    }

    /// The codebook, `BF16 [vocabulary, code]` little-endian.
    pub(crate) fn codebook(&self) -> AppleResult<&[u8]> {
        if let Some(copied) = &self.codebook {
            return Ok(copied);
        }
        let table = self
            .layout
            .placed_table(DSpineTable::Codebook)
            .map_err(|error| malformed(error.to_string()))?;
        match &self.store {
            WeightStore::Shared { arena, base } => arena
                .bytes((base + table.offset) as u64, table.bytes() as u64)
                .ok_or(AppleRefusal::OutOfRange),
            WeightStore::Owned(_) => Err(AppleRefusal::OutOfRange),
        }
    }

    /// **`count` rows from `first_row` of one matrix** as a product reads them: whole interleave
    /// groups, so the view is a run of the matrix's own bytes.
    pub(crate) fn rows(
        &self,
        kind: DSpineMatrix,
        index: usize,
        first_row: usize,
        count: usize,
    ) -> AppleResult<DspineProduct<'_>> {
        let placed = self
            .layout
            .placed_matrix(kind, index)
            .map_err(|error| malformed(error.to_string()))?;
        if !first_row.is_multiple_of(INTERLEAVE_ROWS)
            || !count.is_multiple_of(INTERLEAVE_ROWS)
            || count == 0
            || first_row + count > placed.rows
        {
            return Err(malformed(format!(
                "rows {first_row}..{} of a {}-row DSpine matrix are not whole groups",
                first_row + count,
                placed.rows
            )));
        }
        let (buffer, base) = self.store.buffer();
        let start = placed.step_offset(first_row, 0);
        let length = count * placed.steps() * placed.encoding.step_bytes();
        Ok(DspineProduct {
            view: MetalView::new(buffer, base + placed.offset + start, length)?,
            format: match placed.encoding {
                DSpineEncoding::Q8_0 => BlockFormat::Q8Step,
                DSpineEncoding::Mxfp4 => BlockFormat::Mxfp4,
            },
            rows: narrow(count, "drafter rows")?,
            columns: narrow(placed.columns, "drafter columns")?,
            shift: IMAGE_SHIFT,
        })
    }

    /// One vector of the image, `f32`, as a kernel reads it.
    pub(crate) fn vector(&self, kind: DSpineVector, index: usize) -> AppleResult<MetalView<'_>> {
        let placed = self
            .layout
            .placed_vector(kind, index)
            .map_err(|error| malformed(error.to_string()))?;
        let (buffer, base) = self.store.buffer();
        Ok(MetalView::new(
            buffer,
            base + placed.offset,
            placed.elements * 4,
        )?)
    }

    /// One whole matrix of the image.
    pub(crate) fn matrix(
        &self,
        kind: DSpineMatrix,
        index: usize,
    ) -> AppleResult<DspineProduct<'_>> {
        let placed = self
            .layout
            .placed_matrix(kind, index)
            .map_err(|error| malformed(error.to_string()))?;
        self.rows(kind, index, 0, placed.rows)
    }
}

/// The DSpine drafter attached to an engine: its weights, the walk's host tables, its pool of rings,
/// the draft pass's working buffers and what it drafted ahead.
pub(crate) struct DspineState {
    weights: DspineWeights,
    tables: WalkTables,
    /// The tables' host bytes, counted as host memory the device's price charges while the drafter lives.
    _tables_held: crate::capability::HostPricedOnDevice,
    /// **The tables' promise of the device's fixed class** (host memory the device's own buffers never show, on the one
    /// unified memory): the device's ledger holds them while the drafter lives, so what the device holds after the attach
    /// is what the drafter's charge prices (`crate::dspine::dspine_fixed_bytes`, the walk's two tables).
    _tables_promise: crate::device::ClassPromise,
    /// Positions one ring holds, and the newest a slide keeps.
    ring: usize,
    kept: usize,
    /// Per drafter layer: the pool's rings, `rings` of them, `ring` rows of the key-value width
    /// each, in halves; a ring's logical position `p` lives at its row `p - base[seat]`.
    keys: Vec<MetalBuffer>,
    values: Vec<MetalBuffer>,
    /// Where a slide's kept rows wait between their two copies (`kept` rows of one layer).
    stage: Option<MetalBuffer>,
    /// The rings of the pool: the most seats one draft pass carries (the draft pass's work buffers
    /// are cut for this width, whatever is cut of the rings).
    rings: usize,
    /// **The rings cut**: every ring at attach, or under `OneBudget(P)` one, the others cut and
    /// charged as records when a seat needs one (the memory plan's S4b).
    rings_cut: usize,
    /// The bytes of one ring of one layer's keys (or values).
    ring_bytes: usize,
    /// **The rings as Ring records of the shared table** (ADR-0069 step 4, `tenta_pool_runtime::PoolRecords`): the ring
    /// each seat holds (taken at the seat's first append, given back when its context ends or is lost; a seat past the
    /// pool holds none and drafts nothing) and the free rings in take order. A slot below `rings_cut` holds memory.
    rings_table: tenta_pool_runtime::PoolRecords,
    /// How many positions of each seat's context the ring holds, or `None` when it is unknown.
    held: Vec<Option<usize>>,
    /// The logical position each seat's ring row zero holds.
    base: Vec<usize>,
    /// The draft pass's working buffers, cut at attach for one block of every ring
    /// (`pass::WORK_ROLES` roles); `None` only while a pass holds them.
    work: Option<Vec<MetalBuffer>>,
    /// **The context append's own buffers**, the roles it does not borrow from the target's pass scratch (the rotary
    /// table and the three key-value rows, `pass::APPEND_LENDERS`), kept from one append to the next and grown only when
    /// an append is wider than any before it; `None` before the first append and while an append holds them.
    append: Option<Vec<MetalBuffer>>,
    /// **The context appends planned and not yet run** (`pass::PendingAppend`): the rings' rows
    /// they write are fixed, `held` already counts them.
    pending: pass::PendingAppend,
    /// The rows short passes captured for the planned appends (`pass::STASH_ROWS` a target layer),
    /// cut at the first such pass; `None` before it and while a pass holds it.
    stash: Option<MetalBuffer>,
    /// Tests: every append runs at once, as before the stash, for the planned appends' equality test.
    stash_off: bool,
    /// Where the last draft pass left the last bridge write's residual rows (a role of `work`).
    raw_role: usize,
    /// Whether a draft pass also copies the residual rows after the embedding and after each
    /// layer's attention, MLP and bridge into the trace role (tests).
    trace: bool,
    /// **What the target's last pass chose after each row of each seat**, `(position, token)`: a
    /// greedy request's next anchor is the token its last committed row chose, which is how a round
    /// of seats drafts in one pass before they ask (slice A4).
    selected: Vec<Vec<(usize, u32)>>,
    /// A draft made ahead for a seat: where it stands, its anchor and the proposals.
    prefetched: Vec<Option<(usize, u32, Vec<u32>)>>,
    /// Whether a seat has asked for a draft lately, and the drafts made since it last asked.
    drafting: Vec<bool>,
    quiet: Vec<usize>,
}

impl DspineState {
    /// Positions of `seat`'s context the drafter holds (planned appends counted), `None` unknown.
    pub(super) fn held_at(&self, seat: usize) -> Option<usize> {
        self.held.get(seat).copied().flatten()
    }

    /// Positions one ring holds.
    pub(super) fn ring_positions(&self) -> usize {
        self.ring
    }

    /// The ring `seat` holds, if any.
    fn ring_index(&self, seat: usize) -> Option<usize> {
        self.rings_table
            .slot(tenta_pool_runtime::RecordKind::Ring, seat)
            .and_then(|slot| usize::try_from(slot).ok())
    }

    /// `seat`'s ring, the free cut ring a take reaches first when it holds none; `None` when no cut ring is free.
    fn take_ring(&mut self, seat: usize) -> Option<usize> {
        if self.ring_index(seat).is_none()
            && self
                .rings_table
                .spares(tenta_pool_runtime::RecordTable::Rings)
                == 0
        {
            return None;
        }
        match self
            .rings_table
            .take(tenta_pool_runtime::RecordKind::Ring, seat)
        {
            tenta_pool_runtime::TakeOutcome::Taken { slot, .. } => usize::try_from(slot).ok(),
            _ => None,
        }
    }

    /// Gives `seat`'s ring back to the pool, if it holds one; its planned rows write nothing.
    fn give_ring(&mut self, seat: usize) {
        self.pending.drop_seat(seat);
        let _ = self
            .rings_table
            .give(tenta_pool_runtime::RecordKind::Ring, seat);
    }

    /// `seat`'s context is unknown from here: its ring goes back, and what was drafted ahead for it.
    fn forget(&mut self, seat: usize) {
        if let Some(held) = self.held.get_mut(seat) {
            *held = None;
        }
        self.give_ring(seat);
        self.forget_drafts(seat);
    }

    /// Nothing drafted for `seat` stands: its record of the target's choices, the draft made ahead
    /// and its asking.
    fn forget_drafts(&mut self, seat: usize) {
        if let Some(record) = self.selected.get_mut(seat) {
            record.clear();
        }
        if let Some(slot) = self.prefetched.get_mut(seat) {
            *slot = None;
        }
        if let Some(drafting) = self.drafting.get_mut(seat) {
            *drafting = false;
        }
    }
}

mod head;
pub(super) mod pass;
#[cfg(test)]
pub(crate) use pass::DspineRows;

/// The slots of one table product: its input rows, their half copy and its output rows.
const INPUT: usize = 0;
const HALF: usize = 1;
const OUTPUT: usize = 2;

impl HybridEngine {
    /// **Attaches the DSpine drafter**: reads its image, builds the walk's tables beside this
    /// target's head and holds both. Every seat must hold nothing, the shape must be this target's
    /// and its head one the gather reads (the base logits are its rows).
    pub(crate) fn attach_dspine_image(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        image: DflashImage<'_>,
        declared: &DSpineShape,
    ) -> AppleResult<()> {
        self.attach_dspine_from(
            device,
            arena,
            image,
            declared,
            (DSPINE_RING_POSITIONS, DSPINE_KEPT_POSITIONS),
        )
    }

    /// [`Self::attach_dspine_image`] with each ring cut to `ring` positions, a slide keeping `kept`
    /// (tests: a ring that slides within a dump's positions).
    #[cfg(test)]
    pub(crate) fn attach_dspine_ring(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        image: DflashImage<'_>,
        declared: &DSpineShape,
        (ring, kept): (usize, usize),
    ) -> AppleResult<()> {
        self.attach_dspine_from(device, arena, image, declared, (ring, kept))
    }

    fn attach_dspine_from(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        image: DflashImage<'_>,
        declared: &DSpineShape,
        (ring, kept): (usize, usize),
    ) -> AppleResult<()> {
        // The pass captures one list of layers: the dump's, while it records.
        if self.dump.is_some() {
            return Err(AppleRefusal::NotComputed(
                "--diagnostics dump-features captures the target layers itself; a DSpine drafter \
                 is not attached beside it (write --drafter off)"
                    .to_owned(),
            ));
        }
        // A causal block at `first` reads back to `first + 1 - window`: a slide keeps that much
        // before the block, and the ring has room for the block after it.
        if kept + 1 < declared.window + declared.block_size
            || kept + declared.block_size > ring
            || ring > (u32::MAX / 64) as usize
        {
            return Err(malformed(
                "the DSpine ring cannot keep the attention's window".to_owned(),
            ));
        }
        if (0..self.pool.seats()).any(|seat| self.pool.held(seat) != 0) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        if declared
            .target_layers
            .iter()
            .any(|layer| *layer as usize >= self.plan.layers.len())
        {
            return Err(malformed(
                "the DSpine drafter names a layer this target does not have".to_owned(),
            ));
        }
        self.dspine_head_gathers()?;
        let weights = DspineWeights::from_image(device, &self.widths, image, declared)?;
        let started = Instant::now();
        let rows_mode = self.rows_mode.replace(true);
        let tables = self.dspine_tables(device, arena, &weights);
        self.rows_mode.set(rows_mode);
        let tables = tables?;
        let table_bytes = ((tables.senders.len() + tables.scores.len()) * 2) as u64;
        let tables_promise = device.promise_fixed(table_bytes).map_err(|room| {
            device.named(AppleRefusal::OutOfDeviceMemory {
                charged: table_bytes,
                free: room.free,
            })
        })?;
        let tables_held = crate::capability::HostPricedOnDevice::holding(table_bytes);
        eprintln!(
            "tenta dspine_tables=built senders={}x{} scores={}x{} bytes={} ms={}",
            declared.vocabulary,
            2 * declared.rank,
            declared.vocabulary,
            declared.rank,
            (tables.senders.len() + tables.scores.len()) * 2,
            started.elapsed().as_millis()
        );
        let seats = self.pool.seats();
        let rings = dspine_pool_rings(seats);
        let row = declared.kv_width() * 2;
        // under a budget one ring is cut, the others when a seat needs one (records, S4b)
        let cut = if self.ring_charge(1, 1) > 0 { 1 } else { rings };
        let charge = self.ring_charge(2 * declared.layers, cut * ring * row);
        self.room_for_drafter_rings(device, charge)?;
        // a map past what the device can give is refused before it is made (plan 3.5)
        let free = || crate::seats::device_can_give(device);
        self.pool.guard(charge, free)?;
        let made: AppleResult<(Vec<MetalBuffer>, Vec<MetalBuffer>)> = (0..declared.layers)
            .map(|_| {
                Ok((
                    device.allocate_as(self.pool.holding(), cut * ring * row)?,
                    device.allocate_as(self.pool.holding(), cut * ring * row)?,
                ))
            })
            .collect::<AppleResult<Vec<_>>>()
            .map(|pairs| pairs.into_iter().unzip());
        // a ring map the device refused shrinks the budget (plan 3.5)
        let (keys, values) = self.pool.backed(charge, free, made)?;
        let stage = device.allocate((kept * row).max(4))?;
        let work = pass::work_buffers(device, declared, rings, ring)?;
        // the planned appends' stash and the append's own buffers at the widest append, made here as the charge prices
        // them (`crate::dspine::dspine_working_bytes`), so no pass allocates them and the device holds the drafter's
        // charge from the attach
        let stash = device.allocate(
            (declared.target_layers.len()
                * crate::dspine::DSPINE_STASH_ROWS
                * declared.model_dim
                * 4)
            .max(4),
        )?;
        let widest =
            (crate::placement::METAL_PROMPT_PASS as usize).max(crate::dspine::DSPINE_STASH_ROWS);
        let append = crate::dspine::dspine_append_buffer_bytes(declared, widest)
            .into_iter()
            .zip(crate::dspine::DSPINE_APPEND_LENT)
            .filter_map(|(bytes, lent)| (!lent).then_some(bytes))
            .map(|bytes| device.allocate(bytes.max(4)).map_err(AppleRefusal::from))
            .collect::<AppleResult<Vec<_>>>()?;
        // charged once every buffer is made, so a refused one leaves no charge behind
        self.hold_drafter_rings(true, charge)?;
        self.dspine = Some(Box::new(DspineState {
            weights,
            tables,
            _tables_held: tables_held,
            _tables_promise: tables_promise,
            ring,
            kept,
            keys,
            values,
            stage: Some(stage),
            rings,
            rings_cut: cut,
            ring_bytes: ring * row,
            rings_table: super::dflash::ring_table(seats, rings, cut, charge),
            held: vec![Some(0); seats],
            base: vec![0; seats],
            work: Some(work),
            append: Some(append),
            pending: pass::PendingAppend::for_seats(seats),
            stash: Some(stash),
            stash_off: false,
            raw_role: pass::SPARE,
            trace: false,
            selected: vec![Vec::new(); seats],
            prefetched: vec![None; seats],
            drafting: vec![false; seats],
            quiet: vec![0; seats],
        }));
        Ok(())
    }

    /// **Cuts the rings `seats` need beside the free ones** (`OneBudget(P)`, the memory plan's S4b),
    /// up to the pool's most: each layer's keys and values re-cut one ring larger a ring, the rings
    /// already cut copied in place (a ring's rows stay at their offsets, so no bit moves), the growth
    /// charged to the pool's budget as a record. A growth the budget or the device cannot hold cuts
    /// nothing, and the seats it was for are not followed. The draft pass's work buffers are cut for
    /// the pool's width at attach and do not change.
    pub(in crate::hybrid) fn dspine_make_rings_for(
        &mut self,
        device: &MetalDevice,
        seats: &[usize],
    ) {
        let Some(state) = self.dspine.as_ref() else {
            return;
        };
        let mut wanted: Vec<usize> = seats
            .iter()
            .copied()
            .filter(|seat| *seat < state.held.len() && state.ring_index(*seat).is_none())
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        let grow = wanted
            .len()
            .saturating_sub(
                state
                    .rings_table
                    .spares(tenta_pool_runtime::RecordTable::Rings),
            )
            .min(state.rings.saturating_sub(state.rings_cut));
        if grow == 0 {
            return;
        }
        let (layers, ring_bytes, before) = (
            state.weights.shape.layers,
            state.ring_bytes,
            state.rings_cut,
        );
        if state.keys.len() != layers || state.values.len() != layers {
            // the rings are not where they belong (a pass that failed to give them back)
            return;
        }
        let after = before + grow;
        let old_charge = self.ring_charge(2 * layers, before * ring_bytes);
        let new_charge = self.ring_charge(2 * layers, after * ring_bytes);
        if self
            .room_for_drafter_rings(device, new_charge.saturating_sub(old_charge))
            .is_err()
        {
            return;
        }
        // **a growth past what the device can give is refused before it is made** (plan 3.5): the new
        // rings are cut while the old ones live, so their whole charge is the peak
        let grown = new_charge.saturating_sub(old_charge);
        let free = || crate::seats::device_can_give(device);
        if let Some(can_give) = self.pool.past_device(new_charge, free) {
            let _ = self.pool.refuse_map(grown, can_give);
            return;
        }
        let Some(state) = self.dspine.as_ref() else {
            return;
        };
        let regrown: AppleResult<Vec<MetalBuffer>> = state
            .keys
            .iter()
            .chain(&state.values)
            .map(|old| crate::seats::regrown(device, self.pool.holding(), old, after * ring_bytes))
            .collect();
        // a ring map the device refused shrinks the budget (plan 3.5)
        let Ok(mut regrown) = self.pool.backed(grown, free, regrown) else {
            return;
        };
        if self.hold_drafter_rings(true, new_charge).is_err() {
            return;
        }
        if let Some(state) = self.dspine.as_mut() {
            let values = regrown.split_off(layers);
            state.keys = regrown;
            state.values = values;
            super::dflash::note_rings_cut(
                &mut state.rings_table,
                before..after,
                new_charge.saturating_sub(old_charge) / grow as u64,
            );
            state.rings_cut = after;
        }
    }

    /// The bytes the device allocated for the DSpine pool's rings (tests).
    #[cfg(test)]
    pub(crate) fn dspine_ring_allocated_bytes(&self) -> u64 {
        self.dspine.as_ref().map_or(0, |state| {
            state
                .keys
                .iter()
                .chain(&state.values)
                .map(MetalBuffer::allocated_bytes)
                .sum::<usize>() as u64
        })
    }

    /// The DSpine pool's rings cut.
    pub(crate) fn dspine_rings_cut(&self) -> usize {
        self.dspine.as_ref().map_or(0, |state| state.rings_cut)
    }

    /// **Whether `seat` would cut a DSpine ring as a record** (ADR-0069 A2-5, the records the promised seats still
    /// want): a drafter attached, the seat holding no ring, none free, and the pool not cut to its rings yet.
    pub(crate) fn dspine_ring_wanted(&self, seat: usize) -> bool {
        self.dspine.as_ref().is_some_and(|state| {
            state.ring_index(seat).is_none()
                && state
                    .rings_table
                    .spares(tenta_pool_runtime::RecordTable::Rings)
                    == 0
                && state.rings_cut < state.rings
        })
    }

    /// Lets the DSpine drafter go; its arena is released with its last holder.
    pub(crate) fn detach_dspine(&mut self) {
        self.dspine = None;
        self.release_drafter_rings(true);
        if self.dflash.is_none() {
            self.capture = None;
        }
    }

    /// The target layers whose residual rows the attached DSpine drafter reads, in its order.
    pub(super) fn dspine_capture_layers(&self) -> Vec<usize> {
        self.dspine
            .as_ref()
            .map(|state| {
                state
                    .weights
                    .shape
                    .target_layers
                    .iter()
                    .map(|layer| *layer as usize)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// **Forgets everything the DSpine drafter knows of `seat`**: it holds nothing again, and its
    /// ring goes back to the pool.
    pub(crate) fn dspine_reset(&mut self, seat: usize) {
        if let Some(state) = self.dspine.as_mut() {
            state.give_ring(seat);
            state.forget_drafts(seat);
            if let Some(held) = state.held.get_mut(seat) {
                *held = Some(0);
            }
            if let Some(base) = state.base.get_mut(seat) {
                *base = 0;
            }
        }
    }

    /// **The host's gate let `seat` go** (ABI 86): the DSpine head's proposals made ahead, its record of the target's
    /// choices and its asking are dropped; its context goes at the next pass that carries it
    /// (`HybridEngine::heads_let_go_at_pass`).
    pub(crate) fn dspine_let_go(&mut self, seat: usize) {
        if let Some(state) = self.dspine.as_mut() {
            state.forget_drafts(seat);
        }
    }

    /// **Starts `seat`'s DSpine context at `position`**, as if its ring had slid past everything
    /// before it (a seat attached to a snapshot whose positions this engine's passes never ran).
    pub(crate) fn dspine_start_at(&mut self, seat: usize, position: usize) {
        self.dspine_reset(seat);
        if let Some(state) = self.dspine.as_mut() {
            if let Some(held) = state.held.get_mut(seat) {
                *held = Some(position);
            }
            if let Some(base) = state.base.get_mut(seat) {
                *base = position;
            }
        }
    }

    /// A seat whose verify kept `kept` of the rows it ran from `first`: the context holds
    /// `first + kept`.
    pub(crate) fn dspine_commit(&mut self, seat: usize, first: usize, kept: usize) {
        if let Some(state) = self.dspine.as_mut()
            && let Some(held) = state.held.get_mut(seat)
            && held.is_some_and(|now| now >= first)
        {
            *held = Some(first + kept);
        }
    }

    /// Positions `seat`'s DSpine context holds: `None` when it is unknown, the seat holds no ring
    /// or no DSpine drafter is attached.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn dspine_held(&self, seat: usize) -> Option<usize> {
        self.dspine.as_ref().and_then(|state| {
            state.ring_index(seat)?;
            state.held.get(seat).copied().flatten()
        })
    }

    /// **The walk's tables of the attached DSpine drafter** (tests).
    #[cfg(test)]
    pub(crate) fn dspine_walk_tables(&self) -> Option<&WalkTables> {
        self.dspine.as_deref().map(|state| &state.tables)
    }

    /// **One product of the attached drafter's matrix rows over `inputs`** (`f32 [tokens,
    /// columns]`), answered as `f32 [tokens, rows]` (tests: the packed product of the draft pass's
    /// anchor row).
    #[cfg(test)]
    pub(crate) fn dspine_product(
        &mut self,
        device: &MetalDevice,
        (kind, index, first_row, count): (DSpineMatrix, usize, usize, usize),
        inputs: &[f32],
    ) -> AppleResult<Vec<f32>> {
        let rows_mode = self.rows_mode.replace(true);
        let answer = (|| {
            let state = self.dspine.as_deref().ok_or(AppleRefusal::OutOfRange)?;
            let product = state.weights.rows(kind, index, first_row, count)?;
            let columns = product.columns as usize;
            if columns == 0 || !inputs.len().is_multiple_of(columns) {
                return Err(malformed("inputs of another width".to_owned()));
            }
            self.table_product(device, product, inputs, inputs.len() / columns)
        })();
        self.rows_mode.set(rows_mode);
        answer
    }

    /// **Runs one product of a drafter matrix over `tokens` rows of `inputs`** in its own command
    /// buffer and answers its output, `f32 [tokens, rows]`.
    fn table_product(
        &self,
        device: &MetalDevice,
        product: DspineProduct<'_>,
        inputs: &[f32],
        tokens: usize,
    ) -> AppleResult<Vec<f32>> {
        let rows = product.rows as usize;
        let columns = product.columns as usize;
        let mut set = vec![
            uploaded(device, &floats(inputs))?,
            device.allocate((tokens * columns * 2).max(4))?,
            device.allocate((tokens * rows * 4).max(4))?,
        ];
        self.fresh_product_group();
        {
            let mut batch = device.batch(&mut set)?;
            self.encode_product_view(
                &mut batch,
                product.view,
                product.format,
                (product.rows, product.columns, product.shift),
                narrow(tokens, "table rows")?,
                INPUT,
                OUTPUT,
                HALF,
                true,
            )?;
            batch.finish()?;
        }
        Ok(set[OUTPUT]
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .take(tokens * rows)
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }

    /// No group of products shares a conversion with what came before this one: the next product
    /// makes its own half copy, and quantizes it only if its plane asks.
    pub(super) fn fresh_product_group(&self) {
        self.bf16_words.set(false);
        self.half_given.set(false);
        self.half_ready.set(false);
        self.qdq_pending.set(false);
    }

    /// **Builds the walk's two host tables** (module documentation): `TSV` by the packed plane's
    /// sender and value rows over every token's code, [`SENDER_CHUNK`] codes a product; `TG` by the
    /// target's head over the last write's columns times the output norm's weights,
    /// [`SCORE_CHUNK`] columns a product. Both rounded to BF16, the score table transposed to a row
    /// a token on the host's threads.
    fn dspine_tables(
        &self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        weights: &DspineWeights,
    ) -> AppleResult<WalkTables> {
        let shape = &weights.shape;
        let (d, code, rank) = (shape.model_dim, shape.code, shape.rank);
        let vocabulary = shape.vocabulary as usize;
        let codebook = weights.codebook()?;
        let refused = |error: std::io::Error| malformed(error.to_string());
        // **TSV**: rows rank .. 3 rank of the packed plane are `[G_p; A]`
        let mut senders: Vec<u16> = Vec::new();
        senders
            .try_reserve_exact(vocabulary * 2 * rank)
            .map_err(|error| malformed(format!("the sender table: {error}")))?;
        let mut codes: Vec<f32> = Vec::with_capacity(SENDER_CHUNK * code);
        for first in (0..vocabulary).step_by(SENDER_CHUNK) {
            let count = SENDER_CHUNK.min(vocabulary - first);
            codes.clear();
            for token in first..first + count {
                codes.extend(anchor_code(codebook, code, token as u32).map_err(refused)?);
            }
            let product = weights.rows(DSpineMatrix::Packed, 0, rank, 2 * rank)?;
            let rows = self.table_product(device, product, &codes, count)?;
            senders.extend(rows.iter().map(|value| bf16(*value)));
        }
        // **The last write's columns**: its product over the rank's unit rows
        let last = shape
            .layers
            .checked_sub(1)
            .ok_or_else(|| malformed("a DSpine drafter of no layer".to_owned()))?;
        let mut unit = vec![0.0_f32; rank * rank];
        for (row, values) in unit.chunks_exact_mut(rank).enumerate() {
            values[row] = 1.0;
        }
        let mut weighted = self.table_product(
            device,
            weights.matrix(DSpineMatrix::Write, last)?,
            &unit,
            rank,
        )?;
        if weighted.len() != rank * d || weights.output_norm.len() != d {
            return Err(malformed(
                "the last write's columns are not the model's width".to_owned(),
            ));
        }
        for column in weighted.chunks_exact_mut(d) {
            for (value, weight) in column.iter_mut().zip(&weights.output_norm) {
                *value *= weight;
            }
        }
        // **TG**: the head over SCORE_CHUNK of the 512 weighted columns at a time
        let mut scores: Vec<u16> = Vec::new();
        scores
            .try_reserve_exact(vocabulary * rank)
            .map_err(|error| malformed(format!("the score table: {error}")))?;
        scores.resize(vocabulary * rank, 0);
        let threads = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
        let tokens_a_thread = vocabulary.div_ceil(threads);
        for first in (0..rank).step_by(SCORE_CHUNK) {
            let count = SCORE_CHUNK.min(rank - first);
            let inputs = &weighted[first * d..(first + count) * d];
            let mut set = vec![
                uploaded(device, &floats(inputs))?,
                device.allocate((count * d * 2).max(4))?,
                device.allocate((count * vocabulary * 4).max(4))?,
            ];
            self.fresh_product_group();
            {
                let mut batch = device.batch(&mut set)?;
                self.encode_product(
                    &mut batch,
                    (arena, crate::engine::LayerSource::Arena),
                    self.plan.head,
                    vocabulary,
                    narrow(count, "score columns")?,
                    INPUT,
                    OUTPUT,
                    HALF,
                    true,
                )?;
                batch.finish()?;
            }
            let logits = &set[OUTPUT].as_bytes()[..count * vocabulary * 4];
            std::thread::scope(|scope| {
                for (part, rows) in scores.chunks_mut(tokens_a_thread * rank).enumerate() {
                    scope.spawn(move || {
                        let first_token = part * tokens_a_thread;
                        for (offset, row) in rows.chunks_exact_mut(rank).enumerate() {
                            let token = first_token + offset;
                            for column in 0..count {
                                let at = (column * vocabulary + token) * 4;
                                let value = f32::from_le_bytes([
                                    logits[at],
                                    logits[at + 1],
                                    logits[at + 2],
                                    logits[at + 3],
                                ]);
                                row[first + column] = bf16(value);
                            }
                        }
                    });
                }
            });
        }
        Ok(WalkTables {
            senders,
            scores,
            gate_bias: weights.gate_bias.clone(),
            rank,
        })
    }
}
