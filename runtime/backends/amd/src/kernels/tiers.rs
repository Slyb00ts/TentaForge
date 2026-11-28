// =============================================================================
// File: tiers.rs
// Description: A weight arena across three tiers (ADR-0040): the card's prefix, host memory, and a
//              run of top layers streamed from a spill file through two host-memory staging slots
//              that are verified leaf by leaf before a dispatch may name them, and never rewritten
//              before the submission that read them has been seen to complete.
// Example: let weights = CardWeightArenas::new(context, setup).place(decision)?;
// =============================================================================

//! **One arena, three tiers, and one gate every weight address passes.**
//!
//! A load with no tiers, or with tiers its card and host hold, gets a [`TieredWeights`] that is
//! exactly the [`SplitArena`] it always was: every address is `base + offset`, no slot is cut and
//! no file is made. Only a decision with a streamed run ([`tenta_placement::StreamedRun`]) changes
//! anything, and then:
//!
//! * the arena's layers below the run are the split arena's card and host pieces, and its span
//!   reserves the run's addresses without placing them (`SplitArena::allocate_backed`), so a
//!   pointer that slipped past the gate faults on the card (past the run's first page, which the
//!   placed part ends on) rather than reading another buffer;
//! * the tail — the output head, the embedding and whatever follows the last layer — is one host
//!   buffer of its own, reached at `tail + (offset - tail_start)`;
//! * the run is written, at load, into an unnamed spill file ([`SpillFile`]) — the bytes the load
//!   verified leaf by leaf on arrival (ADR-0035);
//! * a step stages each streamed layer into one of two slots before it names it: the layer's file
//!   range is read unbuffered, **every one of its tensors' 1 MiB leaves is hashed and compared with
//!   the manifest** before a byte reaches the slot, the gaps between tensors are zeroed, and only
//!   then is the slot's address handed out ([`TieredWeights::address`]).
//!
//! **The handoff rule, and why it is a state machine rather than a comment.** A slot names the
//! ticket of the submission whose plan reads it. [`TieredWeights::stage`] refuses a slot any
//! ticket names; a ticket is released only by [`TieredWeights::completed`], which an engine calls
//! after its runner has *waited* on the submission's completion signal — ADR-0032's "proven queue
//! quiescence", at slot granularity. A plan that was built and never submitted released its slots
//! at the next [`TieredWeights::begin_pass`], since no card ever read them; a submission that was
//! handed to the queue and never seen complete leaves its slots named for good, and every later
//! step is refused. A leaf that does not match, a short read or an I/O error poisons the stream:
//! the refusal names the tensor and the leaf, and every later stage answers it again.

use std::io;
use std::path::PathBuf;

use tenta_placement::{ArenaPlacer, PlacementDecision, StreamedRun, StreamingAsk};

use crate::memory::{MemoryBuffer, MemoryKind, SplitArena};
use crate::submit::NativeContext;
use tenta_spill::{
    AlignedBytes, DiskUnit, Poison, READ_THREADS, SPILL_PAGE, SlotLedger, SpillFile, StagedTensor,
    StreamingRefused, refused, stage_into,
};

/// The slots a window stages into (ADR-0040's `W`), re-exported from the neutral ledger. The
/// backend answers `streaming_window_bytes` for this count and refuses any other.
pub use tenta_spill::STAGING_SLOTS;

/// **What a load with a disk tier hands its weight placer** (ADR-0040): the ask the decision is
/// made from, the directory the host named, the manifest's weights tensors and the size every
/// staging slot is cut at — the unit bound `streaming_window_bytes` reported for this shape.
#[derive(Clone, Debug)]
pub struct StreamSetup {
    pub ask: StreamingAsk,
    pub directory: PathBuf,
    pub tensors: Vec<StagedTensor>,
    pub slot_bytes: u64,
}

/// **The part of a model's weight arena one pipeline stage holds** (ADR-0034 group 23,
/// multi-GPU slices E1 and E2): its layers' bytes `[from, to)` and the tail `[tail, arena)` — the
/// output norm, the head and the embedding — less the pieces of the tail it never reads
/// ([`Self::without`]: since E2 the head stays off a stage that does not run it and the embedding
/// off one that does not embed). The kept ranges are packed one after another into one split arena
/// of [`Self::bytes`] bytes, in arena order. Every address is still asked by the model's own
/// offset; an offset this stage does not hold is refused by name rather than read.
///
/// **A rank of a tensor group holds its shards** (ADR-0049 decision 6, slice S24-4): its window is
/// its stage's narrowed to the ranges `tenta_tensor_parallel::residency` answers
/// ([`Self::narrowed`]), one a run of a split tensor the rank keeps, tens of thousands of them for
/// a 27B model; the ranges are kept with their packed starts and looked up by bisection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageWindow {
    /// The kept ranges, `(start, end, packed)` — `packed` where the range begins in the packed
    /// arena — in arena order, disjoint and non-empty.
    kept: std::sync::Arc<[(u64, u64, u64)]>,
    pub arena: u64,
}

impl StageWindow {
    /// The window of `layers` over `unit_starts` (one start a layer, then the tail's start, as
    /// [`crate::kernels::plan::streaming_unit_starts`] answers): the first stage also takes
    /// whatever precedes its first layer, so every byte of the arena belongs to some stage.
    pub fn of(unit_starts: &[u64], layers: std::ops::Range<usize>, arena: u64) -> io::Result<Self> {
        let count = unit_starts.len().saturating_sub(1);
        let (Some(&start), Some(&end), Some(&tail)) = (
            unit_starts.get(layers.start),
            unit_starts.get(layers.end),
            unit_starts.last(),
        ) else {
            return Err(refused(format!(
                "a stage of layers {layers:?} over a model of {count} layers"
            )));
        };
        if layers.is_empty() || layers.end > count || tail > arena {
            return Err(refused(format!(
                "a stage of layers {layers:?} over a model of {count} layers"
            )));
        }
        let from = if layers.start == 0 { 0 } else { start };
        Self::packed(&[(from, end), (tail, arena)], arena)
    }

    /// **The window over `ranges`**, packed in their order: refused unless they are in arena order,
    /// disjoint and inside the arena. An empty range is dropped.
    fn packed(ranges: &[(u64, u64)], arena: u64) -> io::Result<Self> {
        let mut kept = Vec::with_capacity(ranges.len());
        let (mut packed, mut reached) = (0_u64, 0_u64);
        for (start, end) in ranges.iter().copied() {
            if start > end || start < reached || end > arena {
                return Err(refused(format!(
                    "a window range {start}..{end} out of arena order or past an arena of {arena}"
                )));
            }
            if start == end {
                continue;
            }
            kept.push((start, end, packed));
            packed += end - start;
            reached = end;
        }
        Ok(Self {
            kept: kept.into(),
            arena,
        })
    }

    /// **The same window narrowed to `ranges`** (a rank's shards, ADR-0049 slice S24-4): refused
    /// unless this window keeps every byte of every range, so a narrowing never adds one. A range
    /// may run across two kept ranges that meet (a stage's layers and its tail).
    pub fn narrowed(&self, ranges: &[(u64, u64)]) -> io::Result<Self> {
        for (start, end) in ranges.iter().copied() {
            let held: u64 = self
                .pieces(start, end.saturating_sub(start))
                .iter()
                .map(|(_, _, length)| length)
                .sum();
            if held != end.saturating_sub(start) {
                return Err(refused(format!(
                    "a narrowed window keeps {start}..{end}, which this stage does not hold"
                )));
            }
        }
        Self::packed(ranges, self.arena)
    }

    /// **The same window without `hole`**, a range of the tail this stage never reads — the head of
    /// a stage that runs none, the embedding of one that embeds nothing. A hole that is empty or
    /// not wholly inside one kept range of the tail (every range past the first) leaves the window
    /// as it was: keeping a piece is always correct, it only costs its bytes.
    #[must_use]
    pub fn without(self, hole: std::ops::Range<u64>) -> Self {
        if hole.is_empty() {
            return self;
        }
        let Some(index) = (1..self.kept.len()).find(|index| {
            let (start, end, _) = self.kept[*index];
            start <= hole.start && hole.end <= end
        }) else {
            return self;
        };
        let mut pieces: Vec<(u64, u64)> = self.ranges().collect();
        let (start, end) = pieces[index];
        let mut replacement = Vec::with_capacity(2);
        if start < hole.start {
            replacement.push((start, hole.start));
        }
        if hole.end < end {
            replacement.push((hole.end, end));
        }
        pieces.splice(index..=index, replacement);
        Self::packed(&pieces, self.arena).unwrap_or(self)
    }

    /// The kept ranges, `(start, end)`, in arena order.
    pub fn ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.kept.iter().map(|(start, end, _)| (*start, *end))
    }

    /// Bytes the stage holds: its layers and the tail it reads.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.kept
            .last()
            .map_or(0, |(start, end, packed)| packed + (end - start))
    }

    /// The kept range holding the byte at `offset`, if one does.
    fn range_of(&self, offset: u64) -> Option<(u64, u64, u64)> {
        let after = self.kept.partition_point(|(start, _, _)| *start <= offset);
        let range = *self.kept.get(after.checked_sub(1)?)?;
        (offset < range.1).then_some(range)
    }

    /// Where `[offset, offset + length)` lies in the packed arena, or `None` when it is not this
    /// stage's — wholly inside one kept range. `length` zero asks about the byte at `offset`.
    #[must_use]
    pub fn local(&self, offset: u64, length: u64) -> Option<u64> {
        let end = offset.checked_add(length.max(1))?;
        let (start, stop, packed) = self.range_of(offset)?;
        (end <= stop).then_some(packed + (offset - start))
    }

    /// Whether any byte of `[offset, offset + length)` is this stage's.
    #[must_use]
    pub fn touches(&self, offset: u64, length: u64) -> bool {
        !self.pieces(offset, length).is_empty()
    }

    /// **The pieces of `[offset, offset + length)` this stage holds**: `(offset, packed, length)`
    /// of each, in arena order — what a write that crosses a rank's holes places.
    #[must_use]
    pub fn pieces(&self, offset: u64, length: u64) -> Vec<(u64, u64, u64)> {
        let end = offset.saturating_add(length);
        let first = self.kept.partition_point(|(_, stop, _)| *stop <= offset);
        self.kept
            .get(first..)
            .unwrap_or_default()
            .iter()
            .take_while(|(start, _, _)| *start < end)
            .map(|(start, stop, packed)| {
                let from = offset.max(*start);
                (from, packed + (from - start), end.min(*stop) - from)
            })
            .collect()
    }
}

/// The streamed run of a weight arena.
struct WeightStream {
    spill: SpillFile,
    units: Vec<DiskUnit>,
    first_layer: usize,
    slots: Vec<MemoryBuffer>,
    ledger: SlotLedger,
    bounce: AlignedBytes,
    fault: Poison,
    /// Streamed units read, verified and copied, for the operator's line.
    staged_units: u64,
    /// **A diagnostic, never a result**: the time spent reading, and verifying and copying, staged
    /// layers, printed every 1 024 units and when the arena is dropped — `--diagnostics staging-timing`,
    /// read once at the cut.
    timing: Option<[std::time::Duration; 3]>,
}

impl Drop for WeightStream {
    fn drop(&mut self) {
        if let Some([read, verify, _]) = self.timing {
            eprintln!(
                "tenta staging_timing units={} read_ms={} verify_and_copy_ms={} diagnostic=true",
                self.staged_units,
                read.as_millis(),
                verify.as_millis()
            );
        }
    }
}

/// **A weight arena across the card, host memory and a disk tier** (ADR-0040).
pub struct TieredWeights {
    split: SplitArena,
    /// A pipeline stage's part of the arena, or `None` for a whole model.
    window: Option<StageWindow>,
    tail: Option<MemoryBuffer>,
    stream: Option<WeightStream>,
    arena_bytes: u64,
    streamed_from: u64,
    streamed_to: u64,
}

// SAFETY: the argument `unsafe impl Send for ResidentEngine` makes: every buffer here is a mapped
// KFD allocation and a file descriptor, which belong to the process and not to the thread that
// made them, and the arena lives inside an engine behind the plugin's one mutex.
unsafe impl Send for TieredWeights {}

impl std::fmt::Debug for TieredWeights {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TieredWeights")
            .field("arena_bytes", &self.arena_bytes)
            .field("streamed_from", &self.streamed_from)
            .field("streamed_to", &self.streamed_to)
            .finish_non_exhaustive()
    }
}

impl TieredWeights {
    /// **The arena every load before ABI 15 had**: the split arena alone, nothing streamed.
    fn resident(mut split: SplitArena, arena_bytes: u64) -> Self {
        // the arena's card piece is the model's weights on the card's ledger (ADR-0069 step 2a)
        split.hold_card_as(crate::memory::ChargedAs::Weights);
        Self {
            split,
            window: None,
            tail: None,
            stream: None,
            arena_bytes,
            streamed_from: arena_bytes,
            streamed_to: arena_bytes,
        }
    }

    /// **The arena of a decision with a streamed run**: the split arena up to the run, reserving
    /// it; the tail in host memory; the spill file sized for the run; and the slots.
    fn streaming(
        context: &NativeContext,
        arena_bytes: u64,
        on_device: u64,
        run: StreamedRun,
        setup: StreamSetup,
    ) -> io::Result<Self> {
        let starts = setup.ask.unit_starts();
        let layers = starts.len().saturating_sub(1);
        if run.first_layer() >= layers
            || starts.get(run.first_layer()).copied() != Some(run.from())
            || starts.last().copied() != Some(run.to())
            || run.to() > arena_bytes
        {
            return Err(refused(
                "a streamed run that is not a run of the layers it was decided over",
            ));
        }
        let mut units = Vec::with_capacity(layers - run.first_layer());
        let mut cursor = 0_u64;
        for layer in run.first_layer()..layers {
            let (start, end) = match (starts.get(layer), starts.get(layer + 1)) {
                (Some(start), Some(end)) => (*start, *end),
                _ => return Err(refused("a streamed layer past its unit starts")),
            };
            if end - start > setup.slot_bytes {
                return Err(refused(format!(
                    "layer {layer} is {} bytes and a staging slot holds {}: the window the backend \
                     reported for this shape does not hold the model's layers",
                    end - start,
                    setup.slot_bytes
                )));
            }
            let tensors: Vec<StagedTensor> = setup
                .tensors
                .iter()
                .filter(|tensor| tensor.offset < end && tensor.offset + tensor.length > start)
                .cloned()
                .collect();
            if let Some(stray) = tensors
                .iter()
                .find(|tensor| tensor.offset < start || tensor.offset + tensor.length > end)
            {
                return Err(refused(format!(
                    "tensor {} crosses the edge of streamed layer {layer}",
                    stray.name
                )));
            }
            units.push(DiskUnit {
                start,
                end,
                file_offset: cursor,
                tensors,
            });
            cursor += (end - start).div_ceil(SPILL_PAGE) * SPILL_PAGE;
        }
        let mut split = SplitArena::allocate_backed(context, run.to(), run.from(), on_device)?;
        split.hold_card_as(crate::memory::ChargedAs::Weights);
        let tail = if arena_bytes > run.to() {
            Some(MemoryBuffer::allocate(
                context,
                arena_bytes - run.to(),
                MemoryKind::HostData,
            )?)
        } else {
            None
        };
        let spill = SpillFile::create(&setup.directory, cursor)
            .map_err(|error| io::Error::new(error.kind(), StreamingRefused(error.to_string())))?;
        let mut slots = Vec::with_capacity(STAGING_SLOTS);
        for _ in 0..STAGING_SLOTS {
            slots.push(MemoryBuffer::allocate(
                context,
                setup.slot_bytes,
                MemoryKind::HostData,
            )?);
        }
        let widest = units.iter().map(DiskUnit::length).max().unwrap_or(0);
        let bounce = AlignedBytes::zeroed(
            usize::try_from(widest.div_ceil(SPILL_PAGE) * SPILL_PAGE)
                .map_err(|_| io::Error::other("a streamed layer past a word"))?,
        )?;
        Ok(Self {
            split,
            window: None,
            tail,
            stream: Some(WeightStream {
                spill,
                units,
                first_layer: run.first_layer(),
                slots,
                ledger: SlotLedger::default(),
                bounce,
                fault: Poison::default(),
                staged_units: 0,
                timing: crate::diagnostics::on(crate::diagnostics::Instrument::StagingTiming)
                    .then_some([std::time::Duration::ZERO; 3]),
            }),
            arena_bytes,
            streamed_from: run.from(),
            streamed_to: run.to(),
        })
    }

    /// **Places one verified write** where its tier keeps it: the card's or host memory's piece,
    /// the tail, or the spill file. A write never straddles two tiers — the run's edges are layer
    /// edges and every write lies inside one tensor — and one that would is refused.
    pub fn write(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| io::Error::other("a weights write past a word"))?;
        if let Some(window) = &self.window {
            // **A rank of a tensor group places the bytes of the write it keeps** (ADR-0049 slice
            // S24-4): a write across its holes lands piece by piece, packed; one it keeps none of
            // is refused, as a write of another pipeline stage's layers always was.
            let pieces = window.pieces(offset, bytes.len() as u64);
            if pieces.is_empty() {
                return Err(refused(format!(
                    "a weights write of {} bytes at {offset} is not this pipeline stage's",
                    bytes.len()
                )));
            }
            for (at, local, length) in pieces {
                let from = usize::try_from(at - offset)
                    .map_err(|_| io::Error::other("a weights write past a word"))?;
                let to = usize::try_from(length)
                    .ok()
                    .and_then(|length| from.checked_add(length))
                    .ok_or_else(|| io::Error::other("a weights write past a word"))?;
                let piece = bytes
                    .get(from..to)
                    .ok_or_else(|| io::Error::other("a window piece past its write"))?;
                self.split.write(local, piece)?;
            }
            return Ok(());
        }
        let Some(stream) = self.stream.as_mut() else {
            return self.split.write(offset, bytes);
        };
        if end <= self.streamed_from {
            return self.split.write(offset, bytes);
        }
        if offset >= self.streamed_to {
            let tail = self
                .tail
                .as_mut()
                .ok_or_else(|| io::Error::other("a weights write past the arena"))?;
            let at = usize::try_from(offset - self.streamed_to)
                .map_err(|_| io::Error::other("a tail offset past a word"))?;
            return tail.write(at, bytes);
        }
        let unit = stream
            .units
            .iter()
            .find(|unit| unit.start <= offset && end <= unit.end)
            .ok_or_else(|| {
                refused(format!(
                    "a weights write of {} bytes at {offset} crosses the edge of a streamed layer",
                    bytes.len()
                ))
            })?;
        let position = unit.file_offset + (offset - unit.start);
        // **A spill write that fails is the disk tier refusing, not a lost device**: the file is
        // sized sparse and filled here, so a disk that filled up after the host measured it (or an
        // I/O error) surfaces at this call, and crosses as `WeightTiers` with its kind kept.
        stream.spill.write_at(position, bytes).map_err(|error| {
            io::Error::new(
                error.kind(),
                StreamingRefused(format!("the spill file refused a weights write: {error}")),
            )
        })
    }

    /// **The address a dispatch reads the byte at `offset` from, or the refusal** — the one gate.
    ///
    /// Below the run it is the split arena's `base + offset` and past it the tail's; inside it, the
    /// slot holding that layer, and only while the plan being built named it when it was staged.
    /// An offset in a streamed layer nobody staged for this plan is refused before a dispatch is
    /// built, which is what turns "never written" into "never addressable".
    pub fn address(&self, offset: u64) -> io::Result<u64> {
        if let Some(window) = &self.window {
            let local = window.local(offset, 0).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("weights offset {offset} lies in another pipeline stage's layers"),
                )
            })?;
            return Ok(self.split.va() + local);
        }
        let Some(stream) = self.stream.as_ref() else {
            return Ok(self.split.va() + offset);
        };
        if offset < self.streamed_from {
            return Ok(self.split.va() + offset);
        }
        if offset >= self.streamed_to {
            let tail = self
                .tail
                .as_ref()
                .ok_or_else(|| io::Error::other("a weight address past the arena"))?;
            return Ok(tail.va() + (offset - self.streamed_to));
        }
        stream.staged_address(offset)
    }

    /// **What a dispatch adds a plane's offset to**: [`Self::address`] of the plane's first byte,
    /// less that offset. A plane lies in one tier, so the base holds for every byte of it.
    pub fn base_for(&self, offset: u64) -> io::Result<u64> {
        self.address(offset)?
            .checked_sub(offset)
            .ok_or_else(|| io::Error::other("a weight base below address zero"))
    }

    /// **[`Self::base_for`] of a plane `bytes` long, refused unless the whole plane is on this
    /// card**: on a window every byte of it in one kept range (ADR-0049 slice S24-4). A rank of a
    /// tensor group packs its kept runs together, so a plane that crossed one of its holes would
    /// read the next run's bytes in place of the ones it does not hold; this is the refusal.
    pub fn plane_base(&self, offset: u64, bytes: u64) -> io::Result<u64> {
        let Some(window) = &self.window else {
            return self.base_for(offset);
        };
        let local = window.local(offset, bytes).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a plane of {bytes} bytes at weights offset {offset} is not whole on this card"
                ),
            )
        })?;
        (self.split.va() + local)
            .checked_sub(offset)
            .ok_or_else(|| io::Error::other("a weight base below address zero"))
    }

    /// **The address of the run `[offset, offset + bytes)`, whole on this card** ([`Self::plane_base`]).
    pub fn run_address(&self, offset: u64, bytes: u64) -> io::Result<u64> {
        Ok(self.plane_base(offset, bytes)? + offset)
    }

    /// The part of the arena this card holds, when it is a stage or a rank's: `None` for a whole
    /// arena.
    #[must_use]
    pub const fn window(&self) -> Option<&StageWindow> {
        self.window.as_ref()
    }

    /// Whether layer `layer` streams.
    #[must_use]
    pub fn streams_layer(&self, layer: usize) -> bool {
        self.stream.as_ref().is_some_and(|stream| {
            layer >= stream.first_layer && layer - stream.first_layer < stream.units.len()
        })
    }

    /// **Opens a pass**: refuses when a submission that read a staged layer was never seen to
    /// complete, and releases the slots of a plan that was built and never submitted.
    pub fn begin_pass(&mut self) -> io::Result<()> {
        let Some(stream) = self.stream.as_mut() else {
            return Ok(());
        };
        stream.fault.check()?;
        if !stream.ledger.begin_pass() {
            return Err(stream.fault.record_message(
                "a submission that read a streamed layer was never seen to complete; this model \
                 does not step again"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// **Whether staging `layer` needs the plan being built submitted first**: its slot is named
    /// by that plan.
    #[must_use]
    pub fn needs_flush(&self, layer: usize) -> bool {
        self.stream.as_ref().is_some_and(|stream| {
            stream
                .unit_of(layer)
                .is_some_and(|unit| stream.ledger.needs_flush(unit))
        })
    }

    /// **Stages `layer` for the plan being built**: reads it, compares every leaf of every tensor
    /// in it with the manifest, zeroes the gaps and copies it into its slot — or refuses, and a
    /// refusal of the bytes poisons the stream. A no-op for a layer that does not stream.
    pub fn stage(&mut self, layer: usize) -> io::Result<()> {
        match self.stream.as_mut() {
            Some(stream) => match stream.unit_of(layer) {
                Some(unit) => stream.stage(unit),
                None => Ok(()),
            },
            None => Ok(()),
        }
    }

    /// **The plan being built was handed to the queue.** Its slots stay named until
    /// [`Self::completed`].
    pub fn submitting(&mut self) {
        if let Some(stream) = self.stream.as_mut() {
            stream.ledger.submitting();
        }
    }

    /// **The submission was seen to complete**: its slots are free to be rewritten, and the next
    /// plan has a ticket of its own. Called only after the runner waited on its signal.
    pub fn completed(&mut self) {
        if let Some(stream) = self.stream.as_mut() {
            stream.ledger.completed();
        }
    }

    /// Bytes of the arena in the card's own memory.
    #[must_use]
    pub const fn card_bytes(&self) -> u64 {
        self.split.card_bytes()
    }

    /// Bytes of the arena a disk tier streams.
    #[must_use]
    pub const fn streamed_bytes(&self) -> u64 {
        self.streamed_to - self.streamed_from
    }

    /// What the staging slots take of host memory, as allocated; zero without a disk tier.
    #[must_use]
    pub fn staging_bytes(&self) -> u64 {
        self.stream.as_ref().map_or(0, |stream| {
            stream.slots.iter().map(|slot| slot.size() as u64).sum()
        })
    }

    /// What the spill file takes on disk; zero without a disk tier.
    #[must_use]
    pub fn spill_bytes(&self) -> u64 {
        self.stream
            .as_ref()
            .map_or(0, |stream| stream.spill.length())
    }

    /// The first streamed layer, when any streams.
    #[must_use]
    pub fn first_streamed_layer(&self) -> Option<usize> {
        self.stream.as_ref().map(|stream| stream.first_layer)
    }

    /// Whether the spill file is read unbuffered; `None` without a disk tier. Descriptive.
    #[must_use]
    pub fn spill_direct(&self) -> Option<bool> {
        self.stream.as_ref().map(|stream| stream.spill.direct())
    }

    /// Streamed layers staged so far, over the arena's life.
    #[must_use]
    pub fn staged_units(&self) -> u64 {
        self.stream.as_ref().map_or(0, |stream| stream.staged_units)
    }

    /// Copies an arena range out, for the resident part only: a streamed layer is read back
    /// through its slot, never here.
    pub fn read(&self, offset: u64, into: &mut [u8]) -> io::Result<()> {
        if let Some(window) = &self.window {
            let local = window
                .local(offset, into.len() as u64)
                .ok_or_else(|| io::Error::other("a read of another pipeline stage's weights"))?;
            return self.split.read(local, into);
        }
        if offset + into.len() as u64 <= self.streamed_from {
            return self.split.read(offset, into);
        }
        Err(io::Error::other(
            "a read of the weight arena past its resident part",
        ))
    }
}

impl WeightStream {
    fn unit_of(&self, layer: usize) -> Option<usize> {
        let unit = layer.checked_sub(self.first_layer)?;
        (unit < self.units.len()).then_some(unit)
    }

    fn staged_address(&self, offset: u64) -> io::Result<u64> {
        let (index, unit) = self
            .units
            .iter()
            .enumerate()
            .find(|(_, unit)| unit.start <= offset && offset < unit.end)
            .ok_or_else(|| io::Error::other("a weight address in no streamed layer"))?;
        match self
            .ledger
            .named(index)
            .and_then(|slot| self.slots.get(slot))
        {
            Some(slot) => Ok(slot.va() + (offset - unit.start)),
            None => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "weights offset {offset} lies in streamed layer {} and no staging slot holds it \
                     for this plan",
                    self.first_layer + index
                ),
            )),
        }
    }

    fn stage(&mut self, unit: usize) -> io::Result<()> {
        self.fault.check()?;
        if self.ledger.claim(unit)?
            && let Err(error) = self.fill(unit)
        {
            return Err(self.fault.record(&error));
        }
        self.ledger.staged(unit);
        Ok(())
    }

    /// Reads, verifies and copies `unit` into its slot.
    fn fill(&mut self, unit: usize) -> io::Result<()> {
        let layer = self
            .units
            .get(unit)
            .ok_or_else(|| io::Error::other("a streamed layer past the run"))?;
        let length = usize::try_from(layer.length())
            .map_err(|_| io::Error::other("a streamed layer past a word"))?;
        let read_length = usize::try_from(layer.length().div_ceil(SPILL_PAGE) * SPILL_PAGE)
            .map_err(|_| io::Error::other("a streamed layer past a word"))?;
        let read = self
            .bounce
            .bytes_mut()
            .get_mut(..read_length)
            .ok_or_else(|| io::Error::other("a streamed layer past its bounce buffer"))?;
        let started = std::time::Instant::now();
        self.spill.read_at(layer.file_offset, read, READ_THREADS)?;
        let read_at = std::time::Instant::now();
        let bytes = self
            .bounce
            .bytes()
            .get(..length)
            .ok_or_else(|| io::Error::other("a streamed layer past its bounce buffer"))?;
        // **Verified and copied in one parallel pass**: each 1 MiB leaf is hashed out of the bounce
        // buffer and compared with the manifest, and copied into the slot, on its own thread; the
        // bytes that are no tensor's are zeroed. A leaf that does not match refuses the whole layer
        // and the ledger never names the slot, so no card reads what landed in it.
        let slot = self
            .slots
            .get_mut(SlotLedger::slot(unit))
            .ok_or_else(|| io::Error::other("a streamed layer with no slot"))?
            .byte_window_mut(0, length)?;
        stage_into(layer, bytes, slot)?;
        self.staged_units += 1;
        if let Some([read, verify, _]) = self.timing.as_mut() {
            *read += read_at - started;
            *verify += read_at.elapsed();
            if self.staged_units.is_multiple_of(1024) {
                eprintln!(
                    "tenta staging_timing units={} read_ms={} verify_and_copy_ms={} diagnostic=true",
                    self.staged_units,
                    read.as_millis(),
                    verify.as_millis()
                );
            }
        }
        Ok(())
    }
}

impl tenta_placement::Seamed for TieredWeights {
    fn size(&self) -> u64 {
        if self.stream.is_some() {
            self.arena_bytes
        } else {
            self.split.size()
        }
    }

    fn card_bytes(&self) -> u64 {
        self.split.card_bytes()
    }

    fn streamed_bytes(&self) -> u64 {
        TieredWeights::streamed_bytes(self)
    }
}

/// **This card's weight placer** (ADR-0040): the decision `WeightsArena::arena_now` made, placed as
/// the split arena it always was — or, for a decision with a streamed run, as the three tiers.
///
/// A crate-private newtype for the reason [`super::chunk::CardArenas`] is one; its reading is that
/// placer's, so a weight decision is still divided against the context it is placed on.
pub(crate) struct CardWeightArenas<'a> {
    context: &'a NativeContext,
    streaming: Option<StreamSetup>,
    window: Option<StageWindow>,
}

impl<'a> CardWeightArenas<'a> {
    /// The placer of `context`, carrying the setup a disk tier needs, if the load has one.
    pub(crate) const fn new(context: &'a NativeContext, streaming: Option<StreamSetup>) -> Self {
        Self {
            context,
            streaming,
            window: None,
        }
    }

    /// The same placer for one pipeline stage's part of the arena. A stage streams nothing in E1.
    pub(crate) fn windowed(self, window: Option<StageWindow>) -> Self {
        Self { window, ..self }
    }
}

impl<'a> ArenaPlacer for CardWeightArenas<'a> {
    type Arena = TieredWeights;
    type Reading = super::chunk::CardReading<'a>;

    fn reads(&self, reading: &super::chunk::CardReading<'a>) -> bool {
        super::chunk::CardArenas(self.context).reads(reading)
    }

    fn place(self, decision: PlacementDecision) -> io::Result<TieredWeights> {
        let (bytes, on_the_card, run) = decision.into_tiers();
        if let Some(window) = self.window {
            if run.is_some() || self.streaming.is_some() {
                return Err(refused(
                    "a pipeline stage streams no layer from disk in this build",
                ));
            }
            if bytes != window.bytes() {
                return Err(refused(format!(
                    "a stage arena of {bytes} bytes for a window of {}",
                    window.bytes()
                )));
            }
            let mut arena = TieredWeights::resident(
                SplitArena::allocate(self.context, bytes, on_the_card)?,
                window.arena,
            );
            arena.window = Some(window);
            return Ok(arena);
        }
        match (run, self.streaming) {
            (None, _) => Ok(TieredWeights::resident(
                SplitArena::allocate(self.context, bytes, on_the_card)?,
                bytes,
            )),
            (Some(run), Some(setup)) => {
                TieredWeights::streaming(self.context, bytes, on_the_card, run, setup)
            }
            (Some(_), None) => Err(refused(
                "a streamed run decided for a load that set no disk tier",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A stage holds its layers and the tail, packed, and nothing else** (ABI 21 group 23).
    ///
    /// **Mutation.** Drop the tail from the window, let the first stage start at its first layer
    /// rather than zero, or answer an address in another stage's layers: this fails.
    #[test]
    fn a_stage_window_packs_its_layers_and_the_tail_and_refuses_the_rest() {
        // Four layers of 100 bytes from 0, the tail from 400 to 450.
        let starts = [0, 100, 200, 300, 400];
        let first = StageWindow::of(&starts, 0..2, 450).expect("the first stage");
        let second = StageWindow::of(&starts, 2..4, 450).expect("the second stage");
        assert_eq!((first.bytes(), second.bytes()), (250, 250));
        assert_eq!(first.local(150, 10), Some(150));
        assert_eq!(first.local(420, 10), Some(220));
        assert_eq!(first.local(250, 1), None, "another stage's layer");
        assert_eq!(second.local(250, 10), Some(50));
        assert_eq!(second.local(400, 50), Some(200));
        assert_eq!(
            second.local(195, 10),
            None,
            "a write across the stage's edge"
        );
        assert!(
            first.touches(440, 4) && second.touches(440, 4),
            "the tail is every stage's"
        );
        assert!(!first.touches(200, 50) && second.touches(200, 50));
        for (start, end) in [(0, 0), (3, 5), (2, 1)] {
            assert!(
                StageWindow::of(&starts, start..end, 450).is_err(),
                "{start}..{end}"
            );
        }
    }

    /// **A stage leaves out the tail it never reads** (multi-GPU slice E2): the first stage the
    /// head, the last the embedding; the pieces it keeps stay packed in arena order, and a hole
    /// outside one kept tail range leaves the window whole.
    ///
    /// **Mutation.** Keep the hole's bytes, pack the piece after the hole at its old place, or
    /// accept a hole across the layers: this fails.
    #[test]
    fn a_stage_window_leaves_out_the_tail_it_never_reads() {
        // Four layers of 100 bytes, then the head [400, 420), a norm [420, 430) and the embedding
        // [430, 450).
        let starts = [0, 100, 200, 300, 400];
        let first = StageWindow::of(&starts, 0..2, 450)
            .expect("the first stage")
            .without(400..420);
        let last = StageWindow::of(&starts, 2..4, 450)
            .expect("the last stage")
            .without(430..450);
        assert_eq!((first.bytes(), last.bytes()), (230, 230));
        assert_eq!(first.local(410, 4), None, "the head is off the first stage");
        assert_eq!(first.local(420, 10), Some(200));
        assert_eq!(first.local(430, 20), Some(210));
        assert!(!first.touches(400, 20) && first.touches(430, 20));
        assert_eq!(last.local(400, 30), Some(200));
        assert_eq!(
            last.local(440, 1),
            None,
            "the embedding is off the last stage"
        );
        assert_eq!(last.local(250, 10), Some(50));
        let whole = StageWindow::of(&starts, 0..2, 450).expect("the first stage");
        assert_eq!(
            whole.clone().without(150..160),
            whole,
            "a hole in the layers is not cut"
        );
        assert_eq!(
            whole.clone().without(390..410),
            whole,
            "nor one across the tail's edge"
        );
        assert_eq!(whole.clone().without(410..410), whole);
        let middle = whole.without(400..420).without(430..450);
        assert_eq!(middle.bytes(), 210);
        assert_eq!(middle.local(425, 5), Some(205));
    }
    /// **A rank's window is its stage's narrowed to its shards** (ADR-0049 slice S24-4): the kept
    /// ranges packed in order, a write across its holes placed piece by piece, an address in a hole
    /// refused, and a narrowing that would add a byte the stage does not hold refused — while a
    /// range across the stage's layers and its tail, which meet, is held.
    ///
    /// **Mutation caught:** a piece packed at its arena offset, a write's piece clipped at the wrong
    /// end, or a narrowing that keeps a byte outside its stage.
    #[test]
    fn a_ranks_window_holds_its_runs_packed_and_places_a_write_piece_by_piece() {
        let starts = [0, 100, 200, 300, 400];
        let stage = StageWindow::of(&starts, 0..4, 450).expect("every layer");
        let rank = stage
            .narrowed(&[(0, 50), (60, 120), (130, 450)])
            .expect("inside the stage");
        assert_eq!(rank.bytes(), 50 + 60 + 320);
        assert_eq!(rank.local(70, 10), Some(60));
        assert_eq!(rank.local(130, 5), Some(110));
        assert_eq!(rank.local(55, 1), None, "a hole");
        assert_eq!(rank.local(110, 20), None, "a run across a hole");
        assert_eq!(
            rank.local(390, 20),
            Some(370),
            "across the layers and the tail"
        );
        assert_eq!(
            rank.pieces(40, 100),
            vec![(40, 40, 10), (60, 50, 60), (130, 110, 10)]
        );
        assert!(rank.pieces(50, 10).is_empty() && !rank.touches(50, 10));
        assert!(stage.narrowed(&[(0, 460)]).is_err(), "past the arena");
        let first = StageWindow::of(&starts, 0..2, 450).expect("the first stage");
        assert!(
            first.narrowed(&[(150, 250)]).is_err(),
            "another stage's layer"
        );
        assert!(first.narrowed(&[(20, 10)]).is_err(), "out of order");
    }
    use tenta_spill::StagedLeafMismatch;

    /// **A staging fault crosses the plugin as the typed refusal it is** (ADR-0040): a leaf that
    /// does not match as ADR-0035's `ModelChunkMismatch` naming its tensor and leaf, a model the
    /// tiers cannot hold and a refused spill directory as `WeightTiers` — each `INVALID`, none a
    /// lost device a host would fence on.
    ///
    /// **Mutation.** Drop any arm of `device_refusal`'s typed mapping: its row fails.
    #[test]
    fn staging_faults_cross_as_typed_refusals_and_not_as_a_lost_device() {
        use crate::plugin::error::{AmdPluginRefusal, device_refusal};
        use tenta_device::plugin::status::Status;
        let leaf = device_refusal(&io::Error::new(
            io::ErrorKind::InvalidData,
            StagedLeafMismatch {
                tensor: "blk.40.ffn_down.weight".to_owned(),
                leaf: 7,
            },
        ));
        assert_eq!(
            leaf,
            AmdPluginRefusal::ModelChunkMismatch {
                tensor: "blk.40.ffn_down.weight".to_owned(),
                leaf: 7,
            }
        );
        assert_eq!(leaf.status(), Status::INVALID);
        for error in [
            io::Error::new(
                io::ErrorKind::InvalidInput,
                tenta_placement::TierRefusal("no room".to_owned()),
            ),
            io::Error::new(
                io::ErrorKind::NotFound,
                StreamingRefused("no directory".to_owned()),
            ),
            // A spill write the filled-up disk refused at load.
            io::Error::new(
                io::ErrorKind::StorageFull,
                StreamingRefused("the spill file refused a weights write".to_owned()),
            ),
        ] {
            let refusal = device_refusal(&error);
            assert!(
                matches!(refusal, AmdPluginRefusal::WeightTiers(_)),
                "{refusal:?}"
            );
            assert_eq!(refusal.status(), Status::INVALID);
        }
        assert!(matches!(
            device_refusal(&io::Error::other("a queue stopped")),
            AmdPluginRefusal::Device(_)
        ));
    }

    /// **A spill write that fails at load crosses as the disk tier's refusal** (ADR-0040): the file
    /// is sized sparse and filled by the load's writes, so a disk that filled up after the host read
    /// it answers here. The write needs a spill file on a filesystem that can be made to refuse; this
    /// pins that the one spill write in `TieredWeights::write` is wrapped in `StreamingRefused`,
    /// which the row above holds to `WeightTiers`.
    ///
    /// **Mutation.** Return the spill's bare `io::Error`: this fails.
    #[test]
    fn a_failed_spill_write_is_wrapped_as_the_disk_tier_refusing() {
        let code = crate::kernels::schedule::tests::code_without_comments(include_str!("tiers.rs"));
        let write = code
            .split_once("    pub fn write(&mut self, offset: u64, bytes: &[u8])")
            .expect("`TieredWeights::write` is in this file")
            .1
            .split_once("\n    }")
            .expect("and ends")
            .0;
        let spill = write
            .find("stream.spill.write_at(position, bytes)")
            .expect("the spill write");
        let rest = write[spill..].replace(char::is_whitespace, "");
        assert!(
            rest.starts_with("stream.spill.write_at(position,bytes).map_err(|error|{io::Error::new(error.kind(),StreamingRefused("),
            "the spill write's refusal is not wrapped as the disk tier's: {rest}"
        );
    }

    /// **A stream's first fault is kept and answered for ever** (ADR-0040): after a leaf that did
    /// not match, every later step answers that same mismatch — never a healthy stream, and never a
    /// later, different fault in its place.
    ///
    /// **Mutation.** Drop the store of the fault, or let a later fault overwrite the first: a row
    /// fails.
    #[test]
    fn a_poisoned_stream_answers_its_first_fault_for_ever() {
        use crate::plugin::error::{AmdPluginRefusal, device_refusal};
        let mut poison = Poison::default();
        assert!(poison.check().is_ok());
        let first = io::Error::new(
            io::ErrorKind::InvalidData,
            StagedLeafMismatch {
                tensor: "blk.40.attn_q.weight".to_owned(),
                leaf: 3,
            },
        );
        let answered = poison.record(&first);
        let expected = AmdPluginRefusal::ModelChunkMismatch {
            tensor: "blk.40.attn_q.weight".to_owned(),
            leaf: 3,
        };
        assert_eq!(device_refusal(&answered), expected);
        for _ in 0..3 {
            let later = poison
                .check()
                .expect_err("a poisoned stream refuses every step");
            assert_eq!(device_refusal(&later), expected);
        }
        let _ = poison.record_message("a later fault".to_owned());
        let _ = poison.record(&io::Error::other("a spill read failed"));
        assert_eq!(
            device_refusal(&poison.check().expect_err("still poisoned")),
            expected
        );
        let mut other = Poison::default();
        let _ = other.record(&io::Error::other("a spill read failed"));
        assert!(matches!(
            device_refusal(&other.check().expect_err("poisoned")),
            AmdPluginRefusal::WeightTiers(_)
        ));
    }
}
