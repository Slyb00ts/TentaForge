// =============================================================================
// File: weights.rs
// Description: Weight streaming as one mechanism for every backend (ADR-0040 under ADR-0069; the design evidence/TF-P02-104/adr0069-shared-weight-streaming-design-20261121.md): the plan of a load whose top layers stream (its units, the window it costs, where every arena offset lives), the arena split into a resident part, a tail and a spill file, and the one driver that stages a streamed layer into a staging slot before a pass reads it.
// Example: let plan = WeightPlan::decide(&unit_starts, &weights_tensors, ask)?;
// =============================================================================

//! **One plan, one arena, one driver; the device keeps its buffers and its products.**
//!
//! A load whose weights pass what its device holds streams its top layers from an unnamed spill
//! file (`tenta_spill::SpillFile`) through [`tenta_spill::STAGING_SLOTS`] staging slots. Which layers
//! stream is the shared decision (`tenta_placement_host::weight_tiers`). This module is everything
//! between that decision and a dispatch:
//!
//! - [`WeightPlan`] (pure): the streamed layers' units, each with its place in the spill file and
//!   the manifest's tensors inside it; the window the device reports for it ([`window`]); where an
//!   arena offset lives ([`WeightPlan::locate`]); where a plane lies in its unit's slot
//!   ([`WeightPlan::offset_in_unit`]).
//! - [`StreamArena`]: the arena a load writes into, over the device's own buffers
//!   ([`ArenaBuffer`]): the part below the run, the tail past it, and the spill file between.
//! - [`WeightStream`]: the one driver of a pass. It claims a unit's slot from the
//!   [`tenta_spill::SlotLedger`] (never a slot a submission not yet seen complete names), reads the
//!   unit straight into a slot the host can address and checks every leaf there
//!   ([`tenta_spill::stage_in_place`]), and keeps the stream's first fault ([`tenta_spill::Poison`]).
//!
//! **The seam** is the one the store's staging uses (2b-3b): [`StagingSlots`] answers the slots
//! and a slot's host bytes. Finishing the open work at a slot reuse is the engine's: on a device
//! whose open work borrows the slots' memory (a Metal command buffer encoding over a set that holds
//! them) the driver cannot finish it itself, so it answers [`StreamStep::CutFirst`] and the engine
//! finishes, calls [`WeightStream::cut`], stages and reopens.

use std::io;

use tenta_placement_host::{SPILL_PAGE, StreamingAsk, WeightTiers, weight_tiers};
use tenta_spill::{
    DiskUnit, Poison, READ_THREADS, STAGING_SLOTS, SlotLedger, SpillFile, StagedTensor, refused,
    stage_in_place,
};

/// `bytes` rounded up to `page`.
fn paged(bytes: u64, page: u64) -> io::Result<u64> {
    bytes
        .checked_next_multiple_of(page.max(1))
        .ok_or_else(|| refused("a streamed unit past a word"))
}

/// **The window a load's streamed run costs** (ABI 19 group 19's report): [`STAGING_SLOTS`] slots
/// of the widest unit, each in whole `page`s (a unit is read straight into its slot, so no read
/// buffer stands beside them), the units, and the bytes that never stream (`resident_bytes`, the
/// tail the caller measured).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub slots: u64,
    pub unit_bytes: u64,
    pub window_bytes: u64,
    pub units: u64,
    pub resident_bytes: u64,
}

/// **The window of `unit_starts`** (one start a layer, then the tail's start) with `resident_bytes`
/// that never stream, at the device's `page`.
///
/// # Errors
///
/// A refusal (`tenta_spill::StreamingRefused`) for no layer or a size past a word.
pub fn window(unit_starts: &[u64], resident_bytes: u64, page: u64) -> io::Result<Window> {
    if unit_starts.len() < 2 {
        return Err(refused("a manifest with no layer streams nothing"));
    }
    let unit_bytes = widest_unit(unit_starts);
    Ok(Window {
        slots: STAGING_SLOTS as u64,
        unit_bytes,
        window_bytes: paged(unit_bytes, page)?
            .checked_mul(STAGING_SLOTS as u64)
            .ok_or_else(|| refused("a window past a word"))?,
        units: (unit_starts.len() - 1) as u64,
        resident_bytes,
    })
}

/// The widest unit of `unit_starts`.
fn widest_unit(unit_starts: &[u64]) -> u64 {
    unit_starts
        .windows(2)
        .map(|pair| match pair {
            [start, next] => next.saturating_sub(*start),
            _ => 0,
        })
        .max()
        .unwrap_or(0)
}

/// **Where a range of the arena lives** ([`WeightPlan::locate`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// In the part below the streamed run, at this offset of it.
    Resident(usize),
    /// In the tail, at this offset of it.
    Tail(usize),
    /// Inside streamed unit `unit`, at this byte of the spill file.
    Spilled { unit: usize, file_offset: u64 },
}

/// **The plan of a load whose top layers may stream** (ADR-0040): the shared decision, where the
/// weights span starts, the arena's length, one staging slot's size, the streamed layers' units and
/// the first streamed layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightPlan {
    /// The shared three-tier decision, in weights-span offsets.
    pub decision: WeightTiers,
    /// Where the weights span starts in the arena.
    pub weights_base: u64,
    /// The arena's length.
    pub arena_bytes: u64,
    /// One staging slot: the widest unit, in whole pages.
    pub slot_bytes: u64,
    /// The streamed layers' units, in weights-span offsets, each with its place in the spill file
    /// (whole [`SPILL_PAGE`]s) and the manifest's tensors inside it.
    pub units: Vec<DiskUnit>,
    /// The first streamed layer.
    pub first_layer: usize,
}

/// **What a load asks the plan of**: the arena's figures and the host's tier ceilings.
#[derive(Clone, Copy, Debug)]
pub struct PlanAsk {
    /// `(arena offset, length)` of the weights span.
    pub weights_span: (u64, u64),
    /// Where the weights records end, in weights-span offsets (the tail's end).
    pub weights_end: u64,
    /// The arena's length.
    pub arena_bytes: u64,
    /// The host tier's ceiling (`WeightTiersRepr::host_bytes`).
    pub host_bytes: u64,
    /// The disk tier's ceiling (`WeightTiersRepr::disk_bytes`).
    pub disk_bytes: u64,
    /// What the device leaves the resident weights.
    pub on_device: u64,
    /// The device's page.
    pub page: u64,
}

impl WeightPlan {
    /// **The plan of one load**: `unit_starts` (one start a layer, then the tail's start, in
    /// weights-span offsets) and the weights `tensors` (each with its leaves), through the shared
    /// decision under the ask's ceilings.
    ///
    /// # Errors
    ///
    /// A refusal naming the figures where no run fits, the weights records pass the span, or a
    /// tensor crosses a streamed unit's edge.
    pub fn decide(unit_starts: &[u64], tensors: &[StagedTensor], ask: PlanAsk) -> io::Result<Self> {
        let window = window(unit_starts, 0, ask.page)?;
        if ask.weights_end > ask.weights_span.1 {
            return Err(refused(format!(
                "the weights records end at {}, past the weights span's {} bytes",
                ask.weights_end, ask.weights_span.1
            )));
        }
        let streaming = StreamingAsk::new(
            unit_starts.to_vec(),
            ask.host_bytes,
            window.window_bytes,
            ask.disk_bytes,
        )?;
        let decision = weight_tiers(ask.weights_end, ask.on_device, &streaming)?;
        let slot_bytes = paged(window.unit_bytes, ask.page)?;
        let mut units = Vec::new();
        let mut file_offset = 0_u64;
        if decision.streams() {
            for layer in decision.first_streamed()..unit_starts.len() - 1 {
                let (Some(&start), Some(&end)) =
                    (unit_starts.get(layer), unit_starts.get(layer + 1))
                else {
                    break;
                };
                let inside: Vec<StagedTensor> = tensors
                    .iter()
                    .filter(|tensor| {
                        tensor.offset < end && tensor.offset.saturating_add(tensor.length) > start
                    })
                    .cloned()
                    .collect();
                if let Some(stray) = inside.iter().find(|tensor| {
                    tensor.offset < start || tensor.offset.saturating_add(tensor.length) > end
                }) {
                    return Err(refused(format!(
                        "tensor {} crosses the edge of streamed layer {layer}",
                        stray.name
                    )));
                }
                units.push(DiskUnit {
                    start,
                    end,
                    file_offset,
                    tensors: inside,
                });
                file_offset = file_offset
                    .checked_add(paged(end - start, SPILL_PAGE)?)
                    .ok_or_else(|| refused("a spill file past a word"))?;
            }
        }
        Ok(Self {
            decision,
            weights_base: ask.weights_span.0,
            arena_bytes: ask.arena_bytes,
            slot_bytes,
            units,
            first_layer: decision.first_streamed(),
        })
    }

    /// Whether any layer streams.
    #[must_use]
    pub const fn streams(&self) -> bool {
        self.decision.streams()
    }

    /// The arena offset the resident part ends at: everything below the streamed run.
    #[must_use]
    pub const fn resident_end(&self) -> u64 {
        self.weights_base + self.decision.streamed_from()
    }

    /// The arena offset the tail starts at: everything past the streamed run.
    #[must_use]
    pub const fn tail_start(&self) -> u64 {
        self.weights_base + self.decision.streamed_to()
    }

    /// Bytes of the weights the disk streams.
    #[must_use]
    pub const fn streamed_bytes(&self) -> u64 {
        self.decision.streamed()
    }

    /// The bytes the spill file holds: every unit in whole [`SPILL_PAGE`]s.
    #[must_use]
    pub fn spill_bytes(&self) -> u64 {
        self.units.last().map_or(0, |unit| {
            unit.file_offset + unit.length().div_ceil(SPILL_PAGE) * SPILL_PAGE
        })
    }

    /// The unit layer `layer` is, when it streams.
    #[must_use]
    pub fn unit_of(&self, layer: usize) -> Option<usize> {
        layer
            .checked_sub(self.first_layer)
            .filter(|unit| *unit < self.units.len())
    }

    /// **Where `[at, at + length)` of the arena lives**: the resident part, the tail, or a streamed
    /// unit's bytes in the spill file; `None` for a range across two parts, across a unit's edge or
    /// past the arena.
    #[must_use]
    pub fn locate(&self, at: u64, length: u64) -> Option<Place> {
        let end = at.checked_add(length)?;
        if end > self.arena_bytes {
            return None;
        }
        if end <= self.resident_end() {
            return Some(Place::Resident(usize::try_from(at).ok()?));
        }
        if at >= self.tail_start() {
            return Some(Place::Tail(usize::try_from(at - self.tail_start()).ok()?));
        }
        let relative = at.checked_sub(self.weights_base)?;
        let (unit, found) = self
            .units
            .iter()
            .enumerate()
            .find(|(_, unit)| unit.start <= relative && relative + length <= unit.end)?;
        Some(Place::Spilled {
            unit,
            file_offset: found.file_offset + (relative - found.start),
        })
    }

    /// **Where a plane of `bytes` at weights-span `offset` lies in unit `unit`'s slot**, refused
    /// when it is not wholly inside the unit (a slot is as long as the widest unit, so a plane past
    /// a shorter unit's end would read what the slot held before).
    ///
    /// # Errors
    ///
    /// A refusal naming the plane's place.
    pub fn offset_in_unit(&self, unit: usize, offset: u64, bytes: u64) -> io::Result<usize> {
        let found = self
            .units
            .get(unit)
            .ok_or_else(|| refused(format!("streamed unit {unit} is not in the plan")))?;
        offset
            .checked_sub(found.start)
            .filter(|inside| {
                inside
                    .checked_add(bytes)
                    .is_some_and(|end| end <= found.length())
            })
            .and_then(|inside| usize::try_from(inside).ok())
            .ok_or_else(|| refused("a streamed plane outside its unit"))
    }
}

/// **A part of an arena the host writes and reads by its own offsets**: the device maps an offset
/// to its memory itself (one host-visible buffer; a split of card and host pieces; a rank's packed
/// window of the arena), so the arena never needs the part as one slice.
pub trait ArenaBuffer {
    /// The part's length.
    fn length(&self) -> u64;
    /// The bytes `[at, at + length)` of the part, where the host can read them in place.
    fn read(&self, at: usize, length: usize) -> Option<&[u8]>;
    /// Writes `bytes` at `at` of the part.
    ///
    /// # Errors
    ///
    /// The device's refusal of the write (past the part, or memory it does not write).
    fn write(&mut self, at: usize, bytes: &[u8]) -> io::Result<()>;
}

/// **Host memory as an arena part**: what a load stages into where the device's memory is the
/// host's, and what a test writes into.
impl ArenaBuffer for Vec<u8> {
    fn length(&self) -> u64 {
        self.len() as u64
    }

    fn read(&self, at: usize, length: usize) -> Option<&[u8]> {
        self.get(at..at.checked_add(length)?)
    }

    fn write(&mut self, at: usize, bytes: &[u8]) -> io::Result<()> {
        at.checked_add(bytes.len())
            .and_then(|end| self.get_mut(at..end))
            .ok_or_else(|| misrouted("a write past the buffer".to_owned()))?
            .copy_from_slice(bytes);
        Ok(())
    }
}

/// A routing refusal of the arena (a range across two parts, or past the arena): the caller's
/// error, never the disk tier refusing.
fn misrouted(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// **The arena a load writes into**: one buffer when nothing streams; else the part below the run,
/// the tail past it and the spill file, routed by the plan.
pub struct StreamArena<B> {
    resident: B,
    stream: Option<StreamedParts<B>>,
}

/// The parts of an arena whose top layers stream.
pub struct StreamedParts<B> {
    pub tail: B,
    pub spill: SpillFile,
    pub plan: WeightPlan,
}

impl<B: ArenaBuffer> StreamArena<B> {
    /// An arena held whole in one buffer.
    pub const fn whole(resident: B) -> Self {
        Self {
            resident,
            stream: None,
        }
    }

    /// An arena whose run streams: `resident` holds `[0, plan.resident_end())` (the smallest buffer
    /// the device makes where that is empty: nothing reads it), `tail` holds `[plan.tail_start(),
    /// plan.arena_bytes)`, and `spill` the run.
    pub const fn streamed(resident: B, tail: B, spill: SpillFile, plan: WeightPlan) -> Self {
        Self {
            resident,
            stream: Some(StreamedParts { tail, spill, plan }),
        }
    }

    /// The resident part.
    pub const fn resident(&self) -> &B {
        &self.resident
    }

    /// The resident part, to lay what a backend reads in an order of its own once every byte is verified.
    pub const fn resident_mut(&mut self) -> &mut B {
        &mut self.resident
    }

    /// The streamed parts, when layers stream.
    pub const fn stream(&self) -> Option<&StreamedParts<B>> {
        self.stream.as_ref()
    }

    /// The streamed parts, to change (a test corrupts the spill file through them).
    pub fn stream_mut(&mut self) -> Option<&mut StreamedParts<B>> {
        self.stream.as_mut()
    }

    /// The arena's length.
    pub fn arena_bytes(&self) -> u64 {
        match &self.stream {
            Some(stream) => stream.plan.arena_bytes,
            None => self.resident.length(),
        }
    }

    /// Bytes of the weights on disk: none for a whole arena.
    pub fn weights_on_disk(&self) -> u64 {
        self.stream
            .as_ref()
            .map_or(0, |stream| stream.plan.streamed_bytes())
    }

    /// **The bytes `[at, at + length)` of the arena**, when they are held in memory.
    pub fn bytes(&self, at: u64, length: u64) -> Option<&[u8]> {
        let length = usize::try_from(length).ok()?;
        match &self.stream {
            None => self.resident.read(usize::try_from(at).ok()?, length),
            Some(stream) => match stream.plan.locate(at, length as u64)? {
                Place::Resident(start) => self.resident.read(start, length),
                Place::Tail(start) => stream.tail.read(start, length),
                Place::Spilled { .. } => None,
            },
        }
    }

    /// **Writes `bytes` at the arena offset `at`**: into the resident part or the tail, or, for a
    /// write inside the streamed run, into the spill file at its unit's place.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a write across two parts or past the arena; a spill write the file
    /// refused crosses as the disk tier refusing (`tenta_spill::StreamingRefused`, its kind kept:
    /// a disk that filled after the host measured it, or an I/O error), never as a lost device.
    pub fn write(&mut self, at: u64, bytes: &[u8]) -> io::Result<()> {
        let length = bytes.len() as u64;
        let place = match &self.stream {
            None => Place::Resident(
                usize::try_from(at)
                    .map_err(|_| misrouted("a weights write past a word".to_owned()))?,
            ),
            Some(stream) => stream.plan.locate(at, length).ok_or_else(|| {
                misrouted(format!(
                    "a weights write of {length} bytes at {at} crosses two parts of the arena or \
                     a streamed layer's edge"
                ))
            })?,
        };
        match place {
            Place::Resident(start) => self.resident.write(start, bytes),
            Place::Tail(start) => match self.stream.as_mut() {
                Some(stream) => stream.tail.write(start, bytes),
                None => Err(misrouted("a tail write on an arena held whole".to_owned())),
            },
            Place::Spilled { file_offset, .. } => {
                let stream = self.stream.as_mut().ok_or_else(|| {
                    misrouted("a streamed write on an arena held whole".to_owned())
                })?;
                stream.spill.write_at(file_offset, bytes).map_err(|error| {
                    io::Error::new(
                        error.kind(),
                        tenta_spill::StreamingRefused(format!(
                            "the spill file refused a weights write: {error}"
                        )),
                    )
                })
            }
        }
    }
}

/// **The staging slots a device holds for a streamed run** (the seam the store's staging shares):
/// [`STAGING_SLOTS`] slots, each a buffer of at least the plan's slot size.
pub trait StagingSlots {
    /// The bytes of slot `slot` the host writes into, or `None` where the slot is device memory
    /// only a copy fills (no device of this mechanism yet).
    fn slot_host(&mut self, slot: usize) -> Option<&mut [u8]>;
}

/// **Where a layer's planes are for the open work** ([`WeightStream::step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamStep {
    /// The arena held in memory: the layer does not stream.
    Arena,
    /// The slot `slot` holds streamed unit `unit`, staged for the open work.
    Slot { slot: usize, unit: usize },
    /// **The open work names the slot this layer needs**: the engine finishes it (and waits for
    /// it), calls [`WeightStream::cut`], stages from this layer ([`WeightStream::stage_from`]) and
    /// asks again.
    CutFirst,
}

/// **The one driver of a streamed run's passes**: the slot ledger, the stream's first fault, and
/// the units staged for the open work.
#[derive(Debug, Default)]
pub struct WeightStream {
    ledger: SlotLedger,
    poison: Poison,
    staged: Vec<usize>,
}

impl WeightStream {
    /// **What a word that steps a model must find**: no fault recorded. Asked before anything of a
    /// seat moves, so the first fault answers every later step with the seat where it stood.
    ///
    /// # Errors
    ///
    /// The first fault, again.
    pub fn admit(&self) -> io::Result<()> {
        self.poison.check()
    }

    /// **Opens a pass**: refuses when a submission that read a slot was never seen to complete,
    /// and releases the slots of a plan built and never submitted.
    ///
    /// # Errors
    ///
    /// The first fault, or the refusal that poisons the stream.
    pub fn begin_pass(&mut self) -> io::Result<()> {
        self.poison.check()?;
        self.staged.clear();
        if !self.ledger.begin_pass() {
            return Err(self.poison.record_message(
                "a command buffer that read a staging slot was never seen to complete".to_owned(),
            ));
        }
        Ok(())
    }

    /// **Stages the streamed units from `from` on that the open work can read**: each into its
    /// slot (read from the spill file straight into the slot's host bytes, every leaf checked where
    /// it lies, the whole slot zeroed on a refusal; a unit its slot still holds from completed work
    /// is named again and not read), until a unit's slot is one the open work already names. A
    /// fault poisons the stream and is the refusal.
    ///
    /// # Errors
    ///
    /// The fault, recorded.
    pub fn stage_from<S: StagingSlots>(
        &mut self,
        from: usize,
        plan: &WeightPlan,
        spill: &SpillFile,
        slots: &mut S,
    ) -> io::Result<()> {
        for (unit, disk) in plan.units.iter().enumerate().skip(from) {
            if self.ledger.needs_flush(unit) {
                break;
            }
            let slot = SlotLedger::slot(unit);
            let outcome = self.ledger.claim(unit).and_then(|read| {
                if read {
                    let bytes = slots
                        .slot_host(slot)
                        .ok_or_else(|| io::Error::other("a staging slot the host cannot write"))?;
                    fill(spill, disk, bytes)?;
                }
                Ok(())
            });
            if let Err(error) = outcome {
                return Err(self.poison.record(&error));
            }
            self.ledger.staged(unit);
            self.staged.push(unit);
        }
        Ok(())
    }

    /// **Where layer `layer`'s planes are for the open work**: the arena, a staged slot, or a cut
    /// the engine makes first.
    #[must_use]
    pub fn step(&self, layer: usize, plan: &WeightPlan) -> StreamStep {
        match plan.unit_of(layer) {
            None => StreamStep::Arena,
            Some(unit) if self.staged.contains(&unit) => StreamStep::Slot {
                slot: SlotLedger::slot(unit),
                unit,
            },
            Some(_) => StreamStep::CutFirst,
        }
    }

    /// **The open work was finished and seen to complete**: its slots are free to be rewritten,
    /// and nothing is staged for the work the engine opens next.
    pub fn cut(&mut self) {
        self.ledger.submitting();
        self.ledger.completed();
        self.staged.clear();
    }

    /// **The pass's last work was finished and seen to complete.**
    pub fn completed(&mut self) {
        self.cut();
    }

    /// Records a fault the engine met while streaming (a slot the plan names and the device does
    /// not hold): the stream answers it from now on.
    pub fn poison(&mut self, error: &io::Error) -> io::Error {
        self.poison.record(error)
    }
}

/// **Reads `unit` from the spill file straight into `slot` and checks every leaf where it lies**:
/// the file's padding past the unit is zeroed, and a refusal (a failed read too) leaves the whole
/// slot zeroed, so no byte of a layer that did not match stays where work could read it.
///
/// # Errors
///
/// The read's error or the first leaf that does not match.
pub fn fill(spill: &SpillFile, unit: &DiskUnit, slot: &mut [u8]) -> io::Result<()> {
    let staged = read_and_check(spill, unit, slot);
    if staged.is_err() {
        slot.fill(0);
    }
    staged
}

fn read_and_check(spill: &SpillFile, unit: &DiskUnit, slot: &mut [u8]) -> io::Result<()> {
    let length = usize::try_from(unit.length())
        .map_err(|_| io::Error::other("a streamed layer past a word"))?;
    let read_length = usize::try_from(unit.length().div_ceil(SPILL_PAGE) * SPILL_PAGE)
        .map_err(|_| io::Error::other("a streamed layer past a word"))?;
    let read = slot
        .get_mut(..read_length)
        .ok_or_else(|| io::Error::other("a streamed layer past its slot"))?;
    spill.read_at(unit.file_offset, read, READ_THREADS)?;
    let (layer, padding) = read.split_at_mut(length);
    padding.fill(0);
    stage_in_place(unit, layer)
}

#[cfg(test)]
#[path = "weights_tests.rs"]
mod weights_tests;
