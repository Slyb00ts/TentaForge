// =============================================================================
// File: stage.rs
// Description: One pipeline stage of a model spanned across cards (ADR-0034 group 23, multi-GPU
//              slice E1): its layer range, and the seam through which it receives and hands over
//              every live inter-layer buffer.
// Example: let port = StagePort::open(&context, 0..20, 40, &[rows * hidden * 4])?;
// =============================================================================

//! **A stage runs exactly the single-card kernels over its own layers.** What crosses between two
//! stages is the residual `hidden` and nothing else, copied bit for bit. That is every buffer live
//! at the seam because of two facts the engines hold: the dense engine's stage folds the deferred
//! `projected` contribution of its last layer into `hidden` with an explicit `F32Add` before it
//! exports (so the next stage's first layer owes no add, as a model's first layer owes none); and
//! the hybrid engine's products publish no normalized row (`fuses_residual`/`publishes` answer
//! false), so the next stage's first layer normalizes `hidden` itself — `admit_stage_seam`
//! refuses a stage's pass if a product ever publishes again. The key and value pool is chosen by
//! the host and is one pool across the stages (`one_pool`): a seat's block table maps every
//! stage's own layers the same way. So a spanned model answers the bytes the unspanned one
//! answers, by construction rather than by tolerance.
//!
//! **Two roads across the seam.** E1's: one host-coherent buffer per stage, on the stage's own
//! card: the card writes its outgoing rows into it with `Program::CopyFlat` as the last dispatches
//! of its pass, the host copies what was written into the next stage's seam, and the next stage's
//! first dispatches copy them into its own working buffers. **E2's** ([`PeerLink`]): the receiving
//! stage's seam is in its own card's memory and mapped into the sending card's address space, so
//! the sending card writes the rows straight into it over the bus; a handoff signal in host memory,
//! mapped into both cards, is decremented by the sending queue once those rows are written, and the
//! receiving queue waits on it with a barrier-AND packet — no host copy and no host wait between
//! the two cards. The seam has several slots, so the sending stage can run the next micro-batch or
//! prompt chunk while the receiving one reads this one ([`run_pipelined`]). When a card refuses the
//! peer mapping, the model runs E1's road.

use super::chunk::{COPY_QUAD_BYTES, COPY_QUADS_PER_WORKGROUP};
use super::program::{Dispatch, Program};
use crate::kernels::tiers::StageWindow;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, PoisonError};

/// **Drafter captures one hybrid stage's seam can hand over** (multi-GPU slice E2): a part each
/// beside the residual, for the drafter's target layers that run before the drafter's own stage.
pub const SHIPPED_CAPTURES: usize = 5;

/// Bytes one `Program::CopyFlat` workgroup moves; every copy is a whole number of them.
const COPY_GRAIN: usize = COPY_QUADS_PER_WORKGROUP * COPY_QUAD_BYTES;

/// **What a load hands an engine to cut it as one stage**: the card, the layers, and the part of
/// the weight arena those layers and the tail occupy.
#[derive(Clone, Debug)]
pub struct StageCut {
    pub context: NativeContext,
    pub layers: Range<usize>,
    pub total_layers: usize,
    pub window: StageWindow,
    /// This stage's rank in its tensor-parallel group (ADR-0048, ADR-0049), every layer on each
    /// card; `None` for a stage of a pipeline or a model on one card.
    pub tensor: Option<super::group::TensorRank>,
}

impl StageCut {
    /// Whether this stage embeds tokens (it holds the first layer).
    #[must_use]
    pub const fn first(&self) -> bool {
        self.layers.start == 0
    }

    /// Whether this stage runs the head (it holds the last layer).
    #[must_use]
    pub const fn last(&self) -> bool {
        self.layers.end == self.total_layers
    }
}

/// **A stage's layers and its seam**, held by the engine it was cut for.
#[derive(Debug)]
pub struct StagePort {
    layers: Range<usize>,
    total: usize,
    seam: MemoryBuffer,
    /// Each part of the seam: its offset and its capacity, both whole copy grains.
    parts: Vec<(usize, usize)>,
    /// The bytes of each part the last export wrote, which a handoff copies.
    used: Vec<usize>,
    /// **The peer seams, when the model runs E2's road** ([`PeerLink`]): where this stage writes
    /// the next stage's rows (the next card's seam, as this card addresses it) and where it reads
    /// its own (its card's seam), each as the base of slot zero and the bytes of one slot.
    out: Option<(u64, usize)>,
    into: Option<(u64, usize)>,
    /// The slot this word's export writes and import reads, and the bytes of it the stage before
    /// wrote, which an import is held to.
    slot: usize,
    arrived: usize,
}

/// Rounds `bytes` up to a whole copy grain.
#[must_use]
pub const fn grains(bytes: usize) -> usize {
    bytes.div_ceil(COPY_GRAIN) * COPY_GRAIN
}

impl StagePort {
    /// Cuts the seam on `context`'s card: one part per live buffer, each `capacities[i]` bytes
    /// rounded up to a whole copy grain.
    pub fn open(
        context: &NativeContext,
        layers: Range<usize>,
        total: usize,
        capacities: &[usize],
    ) -> io::Result<Self> {
        if layers.is_empty() || layers.end > total || capacities.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a pipeline stage of layers {layers:?} over {total} layers"),
            ));
        }
        let mut parts = Vec::with_capacity(capacities.len());
        let mut offset = 0_usize;
        for capacity in capacities {
            let capacity = grains(*capacity);
            parts.push((offset, capacity));
            offset += capacity;
        }
        let mut seam = MemoryBuffer::allocate(context, offset as u64, MemoryKind::HostData)?;
        seam.zero()?;
        Ok(Self {
            layers,
            total,
            seam,
            used: vec![0; parts.len()],
            parts,
            out: None,
            into: None,
            slot: 0,
            arrived: 0,
        })
    }

    /// How many parts the seam was cut with.
    #[must_use]
    pub fn parts(&self) -> usize {
        self.parts.len()
    }

    /// **The bytes one slot of this seam holds**: every part, each whole copy grains — what a
    /// [`PeerLink`] between this stage and the next cuts a slot as.
    #[must_use]
    pub fn slot_bytes(&self) -> usize {
        self.parts
            .last()
            .map_or(0, |(offset, capacity)| offset + capacity)
    }

    /// **Moves this stage onto E2's road**: `out` is the next stage's seam (slot zero's address,
    /// slot bytes) for a stage that is not the last, `into` this stage's own for one that is not
    /// the first.
    pub fn link(&mut self, out: Option<(u64, usize)>, into: Option<(u64, usize)>) {
        self.out = out;
        self.into = into;
    }

    /// Whether this stage runs E2's road.
    #[must_use]
    pub const fn linked(&self) -> bool {
        self.out.is_some() || self.into.is_some()
    }

    /// **The slot the next word's export writes and import reads**, and how many bytes of it the
    /// stage before wrote.
    pub fn select_slot(&mut self, slot: usize, arrived: usize) {
        self.slot = slot;
        self.arrived = arrived;
    }

    /// The layers this stage runs.
    #[must_use]
    pub fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    /// Whether this stage embeds tokens.
    #[must_use]
    pub const fn first(&self) -> bool {
        self.layers.start == 0
    }

    /// Whether this stage runs the head.
    #[must_use]
    pub const fn last(&self) -> bool {
        self.layers.end == self.total
    }

    /// **This stage's slice of a whole model's per-layer plans**, refused unless `all` is one
    /// entry a layer of the model the stage was cut from.
    pub fn slice<'a, T>(&self, all: &'a [T]) -> io::Result<&'a [T]> {
        if all.len() != self.total {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a plan of {} layers for a stage of a {}-layer model",
                    all.len(),
                    self.total
                ),
            ));
        }
        all.get(self.layers.clone())
            .ok_or_else(|| io::Error::other("a stage's layers past its model"))
    }

    fn part(&self, index: usize, bytes: usize) -> io::Result<(usize, usize)> {
        let (offset, capacity) = *self
            .parts
            .get(index)
            .ok_or_else(|| io::Error::other("a seam part this stage was not cut with"))?;
        let bytes = grains(bytes);
        if bytes > capacity {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a seam copy of {bytes} bytes into a part of {capacity}"),
            ));
        }
        Ok((offset, bytes))
    }

    /// **The dispatch that hands `bytes` of `source` over through part `index`** — the last of a
    /// non-final stage's pass. Records what the handoff copies.
    pub fn export(&mut self, index: usize, source: u64, bytes: usize) -> io::Result<Dispatch> {
        let (offset, bytes) = self.part(index, bytes)?;
        if let Some(used) = self.used.get_mut(index) {
            *used = bytes;
        }
        // E2: straight into the next card's seam, in this word's slot.
        if let Some((base, slot_bytes)) = self.out {
            let at = base + (self.slot * slot_bytes + offset) as u64;
            return Ok(copy(at, source, bytes));
        }
        Ok(copy(self.seam.va() + offset as u64, source, bytes))
    }

    /// **The dispatch that takes `bytes` of part `index` into `destination`** — the first of a
    /// non-first stage's pass. Refused when the stage before handed over less.
    pub fn import(&self, index: usize, destination: u64, bytes: usize) -> io::Result<Dispatch> {
        let (offset, bytes) = self.part(index, bytes)?;
        Ok(copy(
            destination,
            self.received(index, offset, bytes)?,
            bytes,
        ))
    }

    /// **Where part `index` of this word's rows lies on this card**, held to what the stage before
    /// handed over: `bytes` from the part's start. The address an import copies from, and the one
    /// a stage that reads the rows in place (a drafter's capture) reads.
    pub fn arrived_at(&self, index: usize, bytes: usize) -> io::Result<u64> {
        let (offset, bytes) = self.part(index, bytes)?;
        self.received(index, offset, bytes)
    }

    fn received(&self, index: usize, offset: usize, bytes: usize) -> io::Result<u64> {
        if let Some((base, slot_bytes)) = self.into {
            if offset + bytes > self.arrived {
                return Err(io::Error::other(
                    "a pipeline stage imports rows the stage before it did not hand over",
                ));
            }
            return Ok(base + (self.slot * slot_bytes + offset) as u64);
        }
        if self.used.get(index).copied().unwrap_or(0) < bytes {
            return Err(io::Error::other(
                "a pipeline stage imports rows the stage before it did not hand over",
            ));
        }
        Ok(self.seam.va() + offset as u64)
    }

    /// **Copies what `from`'s last export wrote into `to`'s seam**, part by part. The host side of
    /// the seam in E1: both seams are host-coherent memory, so this is a memory copy.
    pub fn handoff(from: &mut Self, to: &mut Self) -> io::Result<()> {
        if from.parts != to.parts {
            return Err(io::Error::other(
                "two pipeline stages whose seams were cut differently",
            ));
        }
        let mut bytes = Vec::new();
        for (index, &(offset, _)) in from.parts.iter().enumerate() {
            let used = from.used.get(index).copied().unwrap_or(0);
            bytes.resize(used, 0);
            from.seam.read(offset, &mut bytes)?;
            to.seam.write(offset, &bytes)?;
            if let Some(slot) = to.used.get_mut(index) {
                *slot = used;
            }
            if let Some(slot) = from.used.get_mut(index) {
                *slot = 0;
            }
        }
        Ok(())
    }
}

// ---- E2: the peer link between two cards ----------------------------------------------------------

/// The bytes one handoff signal takes: an AMD signal's kind, value, event mailbox and event id,
/// on its own 64-byte line.
const SIGNAL_STRIDE: usize = 64;
/// `AMD_SIGNAL_KIND_USER`: a signal the host and the packet processor both write.
const SIGNAL_KIND_USER: u64 = 1;

/// **The handoff of one word's rows to the next card** (multi-GPU slice E2): the slot of the next
/// stage's seam they go into, the signal the sending queue decrements once they are written, and
/// what to tell the next stage's thread the moment the submission that writes them is committed.
pub(crate) struct Handoff {
    pub range: Range<u64>,
    pub signal: u64,
    pub on_commit: Box<dyn FnMut(usize) + Send>,
}

impl std::fmt::Debug for Handoff {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Handoff")
            .field("range", &self.range)
            .field("signal", &self.signal)
            .finish_non_exhaustive()
    }
}

impl Handoff {
    /// **The bytes of the slot `plan` writes** — the end of the furthest flat copy whose
    /// destination lies in the slot, from the slot's start — or `None` when it writes none of it,
    /// so the handoff waits for the submission that does.
    #[must_use]
    pub fn written_by(&self, plan: &[Dispatch]) -> Option<usize> {
        let word = |dispatch: &Dispatch, at: usize| {
            dispatch
                .arguments
                .iter()
                .find(|(offset, _)| *offset == at)
                .map(|(_, value)| *value)
        };
        let copies = || {
            plan.iter()
                .filter(|dispatch| dispatch.program == Program::CopyFlat)
                .filter_map(|dispatch| Some((word(dispatch, 0)?, word(dispatch, 16)?)))
                .filter(|(destination, _)| self.range.contains(destination))
        };
        // The residual, part zero at the slot's start, is the last thing a stage hands over: the
        // plan that writes it is the one the handoff waits for.
        copies()
            .any(|(destination, _)| destination == self.range.start)
            .then_some(())?;
        copies()
            .map(|(destination, quads)| {
                (destination - self.range.start + quads * COPY_QUAD_BYTES as u64) as usize
            })
            .max()
    }
}

/// **One link between two adjacent stages' cards**: the receiving stage's seam, `slots` slots of
/// `slot_bytes` in its own card's memory and mapped into the sending card's address space, and one
/// handoff signal a slot, in host memory on the sending card and mapped into the receiving one.
struct PeerLink {
    seam: MemoryBuffer,
    signals: MemoryBuffer,
    sender: u32,
    receiver: u32,
    slot_bytes: usize,
    slots: usize,
}

// SAFETY: as `ResidentEngine`'s: the mappings and KFD handles belong to the process, not to a
// thread; a link is used by one holder at a time, through the pool's mutex or its lease.
unsafe impl Send for PeerLink {}

/// A buffer whose peer mapping entered and failed: kept, never freed (ADR-0032).
struct Kept(#[allow(dead_code)] MemoryBuffer);
// SAFETY: as `PeerLink`'s; nothing reads it.
unsafe impl Send for Kept {}

/// **Links no model holds now**, kept for the next spanned load (a peer-mapped buffer is never
/// freed: see [`MemoryBuffer::map_into_peer`]), so a process that loads and releases spanned
/// models holds as many links as it ever held at once.
static IDLE_LINKS: Mutex<Vec<PeerLink>> = Mutex::new(Vec::new());
static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

/// **A spanned model's hold on one [`PeerLink`]**, given back to the pool when it drops.
pub(crate) struct LinkLease {
    link: Option<PeerLink>,
}

impl std::fmt::Debug for LinkLease {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LinkLease")
            .field("slots", &self.slots())
            .field("slot_bytes", &self.slot_bytes())
            .finish()
    }
}

impl LinkLease {
    /// **A link from `sender`'s card to `receiver`'s**, of at least `slot_bytes` a slot and exactly
    /// `slots` slots: an idle one when the pool holds one, else a new one. Refused when either card
    /// refuses the peer mapping — the caller then runs E1's road.
    pub fn open(
        sender: &NativeContext,
        receiver: &NativeContext,
        slot_bytes: usize,
        slots: usize,
    ) -> io::Result<Self> {
        let slot_bytes = grains(slot_bytes);
        {
            let mut idle = IDLE_LINKS.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(index) = idle.iter().position(|link| {
                link.sender == sender.gpu_id()
                    && link.receiver == receiver.gpu_id()
                    && link.slots == slots
                    && link.slot_bytes >= slot_bytes
            }) {
                let mut link = idle.swap_remove(index);
                for slot in 0..slots {
                    link.signals
                        .write_u64_volatile(slot * SIGNAL_STRIDE + 8, 0)?;
                }
                return Ok(Self { link: Some(link) });
            }
        }
        if slots == 0 || slot_bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a peer link of no slots",
            ));
        }
        let keep = |buffer: MemoryBuffer| {
            KEPT.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Kept(buffer));
        };
        let mut seam = MemoryBuffer::allocate(
            receiver,
            (slot_bytes * slots) as u64,
            MemoryKind::DeviceData,
        )?;
        seam.zero()?;
        if let Err(error) = seam.map_into_peer(sender) {
            keep(seam);
            return Err(error);
        }
        let mut signals = match MemoryBuffer::allocate(
            sender,
            (slots * SIGNAL_STRIDE) as u64,
            MemoryKind::HostData,
        ) {
            Ok(signals) => signals,
            Err(error) => {
                keep(seam);
                return Err(error);
            }
        };
        let written = signals.zero().and_then(|()| {
            (0..slots).try_for_each(|slot| {
                signals.write_u64_volatile(slot * SIGNAL_STRIDE, SIGNAL_KIND_USER)
            })
        });
        if let Err(error) = written.and_then(|()| signals.map_into_peer(receiver)) {
            keep(seam);
            keep(signals);
            return Err(error);
        }
        Ok(Self {
            link: Some(PeerLink {
                seam,
                signals,
                sender: sender.gpu_id(),
                receiver: receiver.gpu_id(),
                slot_bytes,
                slots,
            }),
        })
    }

    fn link(&self) -> &PeerLink {
        self.link
            .as_ref()
            .expect("a lease holds its link until it drops")
    }

    /// The slots of the link.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.link.as_ref().map_or(0, |link| link.slots)
    }

    /// The bytes of one slot.
    #[must_use]
    pub fn slot_bytes(&self) -> usize {
        self.link.as_ref().map_or(0, |link| link.slot_bytes)
    }

    /// Slot zero of the receiving seam — the same address on both cards.
    #[must_use]
    pub fn seam_va(&self) -> u64 {
        self.link().seam.va()
    }

    /// **What one word's handoff and gate read**: each slot's address range and its signal.
    #[must_use]
    pub fn plan(&self) -> LinkPlan {
        let link = self.link();
        LinkPlan {
            ranges: (0..link.slots)
                .map(|slot| {
                    let start = link.seam.va() + (slot * link.slot_bytes) as u64;
                    start..start + link.slot_bytes as u64
                })
                .collect(),
            signals: (0..link.slots)
                .map(|slot| link.signals.va() + (slot * SIGNAL_STRIDE) as u64)
                .collect(),
        }
    }
}

impl LinkSignals for LinkLease {
    fn arm(&mut self, slot: usize) -> io::Result<()> {
        let link = self
            .link
            .as_mut()
            .ok_or_else(|| io::Error::other("a lease without its link"))?;
        link.signals.write_u64_volatile(slot * SIGNAL_STRIDE + 8, 1)
    }

    fn release(&mut self, slot: usize) {
        if let Some(link) = self.link.as_mut() {
            let _ = link.signals.write_u64_volatile(slot * SIGNAL_STRIDE + 8, 0);
        }
    }
}

impl Drop for LinkLease {
    fn drop(&mut self) {
        if let Some(link) = self.link.take() {
            IDLE_LINKS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(link);
        }
    }
}

/// **Takes every idle peer link out of the pool** (a card test's fresh start, `executor::reset`):
/// a peer-mapped seam is never freed, so its buffers are kept as a refused link's are (`KEPT`) and a
/// later span opens a link of its own size.
#[cfg(test)]
pub(crate) fn forget_idle_links_for_a_test() {
    let idle: Vec<PeerLink> = IDLE_LINKS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .drain(..)
        .collect();
    let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    for link in idle {
        kept.push(Kept(link.seam));
        kept.push(Kept(link.signals));
    }
}

/// Each slot of one link: the range of the receiving seam it is, and its handoff signal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LinkPlan {
    pub ranges: Vec<Range<u64>>,
    pub signals: Vec<u64>,
}

/// **The two signal writes the host makes on a link**: arming a slot's handoff before the word
/// that hands it over, and releasing it when that word failed after its handoff was committed, so
/// the next card's queue is not left waiting on a signal nothing will decrement.
pub(crate) trait LinkSignals {
    fn arm(&mut self, slot: usize) -> io::Result<()>;
    fn release(&mut self, slot: usize);
}

/// **What a stage's engine does for one word on E2's road**: take the word's slot, gate and
/// handoff; say whether the handoff is still waiting for the submission that writes its rows; and
/// drop whatever is left once the word answered.
pub(crate) trait LinkedStage {
    fn link_word(
        &mut self,
        slot: usize,
        arrived: usize,
        gate: Option<u64>,
        handoff: Option<Handoff>,
    );
    fn handoff_open(&self) -> bool;
    fn unlink(&mut self);
}

/// How one stage's run of one item ended.
#[derive(Debug)]
pub(crate) enum Outcome<T> {
    Done(T),
    Failed(io::Error),
    /// Never started: the stage before handed nothing over, or this stage had stopped.
    NotRun,
}

/// One stage's word, run on one item.
pub(crate) type StageWord<'a, S, T> = Box<dyn FnMut(&mut S, usize) -> io::Result<T> + Send + 'a>;

/// **What the stage threads tell each other**, per link: whether each item was handed over (and
/// how many bytes of its slot) or never will be, and how many items the receiving stage has done
/// with — the room the sending stage may write into.
struct Board {
    state: Mutex<BoardState>,
    moved: Condvar,
}

struct BoardState {
    /// `handed[link][item]`: `None` not yet, `Some(Some(bytes))` committed, `Some(None)` never.
    handed: Vec<Vec<Option<Option<usize>>>>,
    /// `read[link]`: items the receiving stage finished, `usize::MAX` once it stopped.
    read: Vec<usize>,
}

impl Board {
    fn lock(&self) -> std::sync::MutexGuard<'_, BoardState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn hand(&self, link: usize, item: usize, bytes: Option<usize>) {
        let mut state = self.lock();
        if let Some(slot) = state
            .handed
            .get_mut(link)
            .and_then(|items| items.get_mut(item))
            && slot.is_none()
        {
            *slot = Some(bytes);
        }
        drop(state);
        self.moved.notify_all();
    }

    fn wait_handed(&self, link: usize, item: usize) -> Option<usize> {
        let mut state = self.lock();
        loop {
            if let Some(answer) = state.handed[link][item] {
                return answer;
            }
            state = self
                .moved
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn read(&self, link: usize, items: usize) {
        let mut state = self.lock();
        state.read[link] = state.read[link].max(items);
        drop(state);
        self.moved.notify_all();
    }

    /// Waits until the receiver has finished item `item - slots`, so slot `item % slots` is free;
    /// `false` when the receiver stopped.
    fn wait_room(&self, link: usize, item: usize, slots: usize) -> bool {
        let mut state = self.lock();
        loop {
            let read = state.read[link];
            if read == usize::MAX {
                return false;
            }
            if item < read + slots {
                return true;
            }
            state = self
                .moved
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// **A stage thread's departure**, on every exit, a panic's included: whatever it never handed
/// over will not come, and it reads nothing more — so neither neighbour waits for it forever.
struct Departure<'a> {
    board: &'a Board,
    stage: usize,
    stages: usize,
}

impl Drop for Departure<'_> {
    fn drop(&mut self) {
        if self.stage + 1 < self.stages {
            let mut state = self.board.lock();
            for slot in &mut state.handed[self.stage] {
                if slot.is_none() {
                    *slot = Some(None);
                }
            }
        }
        if self.stage > 0 {
            self.board.lock().read[self.stage - 1] = usize::MAX;
        }
        self.board.moved.notify_all();
    }
}

/// **Runs `items` through every stage, each stage on its own thread** (multi-GPU slice E2): stage
/// *s* runs item *k + 1* while stage *s + 1* runs item *k*. Each item is handed over through a slot
/// of the link between them — the sending queue writes it into the receiving card's memory and
/// signals it, the receiving queue waits for that signal on the card — and the receiving thread
/// builds and submits its pass as soon as the sending one has committed the submission that writes
/// it, so neither the copy nor the wait crosses the host. A slot is written again only once the
/// receiving stage has finished the item it held.
///
/// Answers, per stage, how each item ended. A stage that fails runs nothing more, and a stage
/// whose item was never handed over does not run it.
pub(crate) fn run_pipelined<'a, S, L, T>(
    stages: Vec<&'a mut S>,
    links: Vec<&'a mut L>,
    plans: &[LinkPlan],
    items: usize,
    words: Vec<StageWord<'a, S, T>>,
) -> Vec<Vec<Outcome<T>>>
where
    S: LinkedStage + Send,
    L: LinkSignals + Send,
    T: Send,
{
    let count = stages.len();
    assert!(
        count >= 2 && links.len() + 1 == count && plans.len() + 1 == count && words.len() == count,
        "a pipeline of {count} stages takes one link and one plan fewer and one word a stage"
    );
    let board = Arc::new(Board {
        state: Mutex::new(BoardState {
            handed: vec![vec![None; items]; count - 1],
            read: vec![0; count - 1],
        }),
        moved: Condvar::new(),
    });
    let mut links: Vec<Option<&'a mut L>> = links.into_iter().map(Some).collect();
    links.push(None);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(count);
        let mut first = None;
        for (index, ((stage, link), word)) in stages.into_iter().zip(links).zip(words).enumerate() {
            let board = Arc::clone(&board);
            let run = move || drive(index, count, stage, link, word, &board, plans, items);
            if index == 0 {
                first = Some(run);
            } else {
                handles.push(scope.spawn(run));
            }
        }
        let mut answers = Vec::with_capacity(count);
        answers.push(first.map_or_else(Vec::new, |run| run()));
        for handle in handles {
            answers.push(handle.join().unwrap_or_else(|_| {
                (0..items)
                    .map(|_| {
                        Outcome::Failed(io::Error::other("a pipeline stage's thread panicked"))
                    })
                    .collect()
            }));
        }
        answers
    })
}

/// One stage's thread of [`run_pipelined`].
#[allow(clippy::too_many_arguments)]
fn drive<S, L, T>(
    index: usize,
    count: usize,
    stage: &mut S,
    mut link: Option<&mut L>,
    mut word: StageWord<'_, S, T>,
    board: &Arc<Board>,
    plans: &[LinkPlan],
    items: usize,
) -> Vec<Outcome<T>>
where
    S: LinkedStage,
    L: LinkSignals,
{
    let _departure = Departure {
        board,
        stage: index,
        stages: count,
    };
    let last = index + 1 == count;
    let mut outcomes = Vec::with_capacity(items);
    let mut stopped = false;
    for item in 0..items {
        if stopped {
            outcomes.push(Outcome::NotRun);
            continue;
        }
        let arrived = if index > 0 {
            match board.wait_handed(index - 1, item) {
                Some(bytes) => bytes,
                None => {
                    stopped = true;
                    outcomes.push(Outcome::NotRun);
                    continue;
                }
            }
        } else {
            0
        };
        // Every link of one model is cut with the same slot count, so a middle stage reads and
        // writes the same slot index.
        let slot = item % plans[0].signals.len().max(1);
        let gate = (index > 0).then(|| plans[index - 1].signals[slot]);
        let mut handoff = None;
        if !last {
            let plan = &plans[index];
            let slots = plan.signals.len();
            if !board.wait_room(index, item, slots) {
                stopped = true;
                outcomes.push(Outcome::NotRun);
                continue;
            }
            let out = slot % slots;
            let armed = link
                .as_deref_mut()
                .ok_or_else(|| io::Error::other("a stage before the last with no link"))
                .and_then(|link| link.arm(out));
            if let Err(error) = armed {
                stopped = true;
                outcomes.push(Outcome::Failed(error));
                continue;
            }
            let told = Arc::clone(board);
            handoff = Some(Handoff {
                range: plan.ranges[out].clone(),
                signal: plan.signals[out],
                on_commit: Box::new(move |bytes| told.hand(index, item, Some(bytes))),
            });
        }
        stage.link_word(slot, arrived, gate, handoff);
        let result = word(stage, item);
        let open = !last && stage.handoff_open();
        stage.unlink();
        if open {
            // Nothing was handed over, so the next stage does not run this item.
            board.hand(index, item, None);
        } else if !last
            && result.is_err()
            && let Some(link) = link.as_deref_mut()
        {
            // Handed over and then failed: the next card's queue may already wait on the signal.
            link.release(slot);
        }
        if index > 0 {
            board.read(index - 1, item + 1);
        }
        outcomes.push(match result {
            Ok(_) if open => {
                stopped = true;
                Outcome::Failed(io::Error::other(
                    "a pipeline stage answered a word that handed nothing over",
                ))
            }
            Ok(answer) => Outcome::Done(answer),
            Err(error) => {
                stopped = true;
                Outcome::Failed(error)
            }
        });
    }
    outcomes
}

/// One flat copy of whole grains, waiting for everything before it.
pub(crate) fn copy(destination: u64, source: u64, bytes: usize) -> Dispatch {
    let quads = bytes / COPY_QUAD_BYTES;
    Dispatch {
        program: Program::CopyFlat,
        workgroups: (quads / COPY_QUADS_PER_WORKGROUP) as u32,
        barrier: true,
        arguments: vec![(0, destination), (8, source), (16, quads as u64)],
    }
}

/// Ranges one [`Program::CopyList`] dispatch copies at most (kernel-forge's `copy_flat::LIST_RANGES`).
pub(crate) const COPY_LIST_RANGES: usize = 7;

/// **Up to [`COPY_LIST_RANGES`] exact copies a dispatch** (ADR-0049 slice S24-9), each range
/// `(destination, source, bytes)` a whole number of sixteen-byte quads: the range count and the
/// workgroups each range takes (the widest range's) at `0x0`, range `r`'s destination, source and
/// quads at `0x8 + 24 r`. Each range is copied as [`copy_exact`] copies it, one dispatch for a
/// tensor group's slices to all its peers instead of one a peer. No range, no dispatch.
pub(crate) fn copy_list(ranges: &[(u64, u64, usize)]) -> Vec<Dispatch> {
    ranges
        .chunks(COPY_LIST_RANGES)
        .map(|chunk| {
            let quads: Vec<usize> = chunk
                .iter()
                .map(|(_, _, bytes)| bytes.div_ceil(COPY_QUAD_BYTES))
                .collect();
            let reach = quads
                .iter()
                .map(|quads| quads.div_ceil(COPY_QUADS_PER_WORKGROUP))
                .max()
                .unwrap_or(0)
                .max(1);
            let mut arguments = vec![(0, chunk.len() as u64 | ((reach as u64) << 32))];
            for (range, ((destination, source, _), quads)) in chunk.iter().zip(&quads).enumerate() {
                let at = 8 + 24 * range;
                arguments.push((at, *destination));
                arguments.push((at + 8, *source));
                arguments.push((at + 16, *quads as u64));
            }
            Dispatch {
                program: Program::CopyList,
                workgroups: (chunk.len() * reach) as u32,
                barrier: true,
                arguments,
            }
        })
        .collect()
}

/// **A copy of exactly `bytes` bytes, a whole number of sixteen-byte quads** (ADR-0049 slice S24-9):
/// [`copy`]'s program with its last workgroup kept, which the program bounds quad by quad, so a
/// range that is not whole workgroups is copied whole and nothing past it is written. A two-shot
/// slice lands beside its neighbours' in one buffer, which [`copy`]'s whole workgroups would
/// either cut short or overrun.
pub(crate) fn copy_exact(destination: u64, source: u64, bytes: usize) -> Dispatch {
    let quads = bytes.div_ceil(COPY_QUAD_BYTES);
    Dispatch {
        program: Program::CopyFlat,
        workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
        barrier: true,
        arguments: vec![(0, destination), (8, source), (16, quads as u64)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A stage that runs no card: it records what each word was armed with, and its word "commits"
    /// the handoff by calling it, as `DispatchRunner::submit` does after the doorbell.
    #[derive(Default)]
    struct Fake {
        armed: Vec<(usize, usize, Option<u64>, bool)>,
        handoff: Option<Handoff>,
    }

    impl LinkedStage for Fake {
        fn link_word(
            &mut self,
            slot: usize,
            arrived: usize,
            gate: Option<u64>,
            handoff: Option<Handoff>,
        ) {
            self.armed.push((slot, arrived, gate, handoff.is_some()));
            self.handoff = handoff;
        }
        fn handoff_open(&self) -> bool {
            self.handoff.is_some()
        }
        fn unlink(&mut self) {
            self.handoff = None;
        }
    }

    impl Fake {
        fn commit(&mut self, bytes: usize) {
            if let Some(mut handoff) = self.handoff.take() {
                (handoff.on_commit)(bytes);
            }
        }
    }

    #[derive(Default)]
    struct Signals {
        armed: Vec<usize>,
        released: Vec<usize>,
    }

    impl LinkSignals for Signals {
        fn arm(&mut self, slot: usize) -> io::Result<()> {
            self.armed.push(slot);
            Ok(())
        }
        fn release(&mut self, slot: usize) {
            self.released.push(slot);
        }
    }

    fn plan(slots: usize) -> LinkPlan {
        LinkPlan {
            ranges: (0..slots as u64)
                .map(|slot| slot * 100..slot * 100 + 100)
                .collect(),
            signals: (0..slots as u64).map(|slot| 0x1000 + slot * 64).collect(),
        }
    }

    /// **Every item crosses every stage once, in order, through the slot its index names**: the
    /// receiver is gated on that slot's signal and told the bytes the sender's commit reported, and
    /// the sender never runs more than a link's slots ahead of what the receiver finished.
    ///
    /// **Mutation.** Skip the room wait, rotate slots by stage, hand the receiver the wrong bytes or
    /// gate it on the wrong signal: this fails.
    #[test]
    fn items_cross_every_stage_in_order_and_the_sender_stays_within_the_slots() {
        let (mut sender, mut receiver, mut signals) =
            (Fake::default(), Fake::default(), Signals::default());
        let finished = AtomicUsize::new(0);
        let lead = AtomicUsize::new(0);
        let words: Vec<StageWord<'_, Fake, usize>> = vec![
            Box::new(|stage: &mut Fake, item| {
                let ahead = item - finished.load(Ordering::SeqCst).min(item);
                lead.fetch_max(ahead, Ordering::SeqCst);
                stage.commit(10 + item);
                Ok(item)
            }),
            Box::new(|_: &mut Fake, item| {
                std::thread::sleep(std::time::Duration::from_millis(2));
                finished.store(item + 1, Ordering::SeqCst);
                Ok(item * 2)
            }),
        ];
        let answers = run_pipelined(
            vec![&mut sender, &mut receiver],
            vec![&mut signals],
            &[plan(2)],
            5,
            words,
        );
        let done: Vec<Vec<usize>> = answers
            .into_iter()
            .map(|stage| {
                stage
                    .into_iter()
                    .map(|outcome| match outcome {
                        Outcome::Done(value) => value,
                        other => panic!("{other:?}"),
                    })
                    .collect()
            })
            .collect();
        assert_eq!(done, vec![vec![0, 1, 2, 3, 4], vec![0, 2, 4, 6, 8]]);
        assert_eq!(signals.armed, vec![0, 1, 0, 1, 0]);
        assert!(signals.released.is_empty());
        assert_eq!(
            sender
                .armed
                .iter()
                .map(|a| (a.0, a.2, a.3))
                .collect::<Vec<_>>(),
            vec![
                (0, None, true),
                (1, None, true),
                (0, None, true),
                (1, None, true),
                (0, None, true)
            ]
        );
        assert_eq!(
            receiver.armed,
            (0..5)
                .map(|item| (
                    item % 2,
                    10 + item,
                    Some(0x1000 + (item % 2) as u64 * 64),
                    false
                ))
                .collect::<Vec<_>>()
        );
        assert!(
            lead.load(Ordering::SeqCst) <= 2,
            "the sender ran past its slots"
        );
    }

    /// **A sender that fails before handing an item over stops there, and the receiver runs only
    /// what it was handed**; one that fails after handing it over releases the slot's signal, so
    /// the receiver's queue is not left waiting, and the receiver still runs it.
    ///
    /// **Mutation.** Run the receiver on an item never handed over, or drop the release: this fails.
    #[test]
    fn a_failed_sender_hands_over_only_what_it_committed_and_releases_a_committed_slot() {
        for committed in [false, true] {
            let (mut sender, mut receiver, mut signals) =
                (Fake::default(), Fake::default(), Signals::default());
            let words: Vec<StageWord<'_, Fake, ()>> = vec![
                Box::new(move |stage: &mut Fake, item| {
                    if item == 1 {
                        if committed {
                            stage.commit(4);
                        }
                        return Err(io::Error::other("the card stopped"));
                    }
                    stage.commit(4);
                    Ok(())
                }),
                Box::new(|_: &mut Fake, _| Ok(())),
            ];
            let answers = run_pipelined(
                vec![&mut sender, &mut receiver],
                vec![&mut signals],
                &[plan(3)],
                4,
                words,
            );
            let shape = |stage: &[Outcome<()>]| -> Vec<char> {
                stage
                    .iter()
                    .map(|outcome| match outcome {
                        Outcome::Done(()) => 'd',
                        Outcome::Failed(_) => 'f',
                        Outcome::NotRun => '-',
                    })
                    .collect()
            };
            assert_eq!(shape(&answers[0]), vec!['d', 'f', '-', '-']);
            if committed {
                assert_eq!(shape(&answers[1]), vec!['d', 'd', '-', '-']);
                assert_eq!(signals.released, vec![1]);
            } else {
                assert_eq!(shape(&answers[1]), vec!['d', '-', '-', '-']);
                assert!(signals.released.is_empty());
            }
        }
    }

    /// **A receiver that fails frees its sender**: the sender stops waiting for room and runs
    /// nothing more, rather than waiting forever on a slot nobody will read.
    #[test]
    fn a_failed_receiver_stops_the_sender_instead_of_hanging_it() {
        let (mut sender, mut receiver, mut signals) =
            (Fake::default(), Fake::default(), Signals::default());
        let words: Vec<StageWord<'_, Fake, ()>> = vec![
            Box::new(|stage: &mut Fake, _| {
                stage.commit(1);
                Ok(())
            }),
            Box::new(|_: &mut Fake, _| Err(io::Error::other("the second card stopped"))),
        ];
        let answers = run_pipelined(
            vec![&mut sender, &mut receiver],
            vec![&mut signals],
            &[plan(1)],
            6,
            words,
        );
        assert!(matches!(answers[1][0], Outcome::Failed(_)));
        let ran = answers[0]
            .iter()
            .filter(|outcome| matches!(outcome, Outcome::Done(())))
            .count();
        assert!(
            ran <= 2,
            "the sender ran {ran} items past a stopped receiver"
        );
    }

    /// **The handoff takes the plan that writes into its slot, and reports how far it wrote.**
    #[test]
    fn a_handoff_is_written_by_the_copy_into_its_slot_only() {
        let handoff = Handoff {
            range: 0x10_000..0x20_000,
            signal: 0x40,
            on_commit: Box::new(|_| {}),
        };
        let elsewhere = copy(0x30_000, 0x1000, COPY_GRAIN);
        assert_eq!(handoff.written_by(std::slice::from_ref(&elsewhere)), None);
        // A capture part alone is not the handoff; with the residual it is, as far as it went.
        let capture = copy(0x10_000 + COPY_GRAIN as u64, 0x1000, 2 * COPY_GRAIN);
        assert_eq!(handoff.written_by(std::slice::from_ref(&capture)), None);
        let residual = copy(0x10_000, 0x1000, COPY_GRAIN);
        assert_eq!(
            handoff.written_by(&[elsewhere, capture, residual]),
            Some(3 * COPY_GRAIN)
        );
    }

    /// A copy is a whole number of grains, so a seam part is cut and copied in grains.
    #[test]
    fn a_seam_part_is_whole_copy_grains() {
        assert_eq!(grains(1), COPY_GRAIN);
        assert_eq!(grains(COPY_GRAIN), COPY_GRAIN);
        assert_eq!(grains(5120 * 4 * 3), 65_536);
        let dispatch = copy(0x2000, 0x1000, grains(16_384));
        assert_eq!(dispatch.workgroups, 2);
        assert!(dispatch.barrier);
    }

    /// **E3-0 for ADR-0048 option B: the cost of one cross-card exchange of partial sums.**
    ///
    /// Each card writes a partial of `bytes` into the other card's seam with `Program::CopyFlat`,
    /// timed on the sending card's queue. The submission returns when the copy has completed, so each
    /// figure is the copy plus its completion; the barrier-AND that orders the receiving card is not
    /// included, and a real all-reduce pays it on top. Sizes: 8 rows of 5120 features in f16 and f32,
    /// and 16 rows in f32.
    ///
    /// Run by hand, on both frozen cards, under the card lock:
    /// `cargo test -p tenta-backend-amd --features amd -- --ignored
    /// two_cards_exchange_latency --nocapture`
    #[test]
    #[ignore = "needs both cards: measures the cross-card exchange, run by hand under the card lock"]
    fn two_cards_exchange_latency() -> io::Result<()> {
        use crate::discovery::Device;
        use crate::kernels::qwen::DispatchRunner;
        const TRIALS: usize = 30;
        const WARMUP: usize = 5;
        for (label, bytes) in [
            ("8rows_f16", 8 * 5120 * 2),
            ("8rows_f32", 8 * 5120 * 4),
            ("16rows_f32", 16 * 5120 * 4),
            ("32rows_f32", 32 * 5120 * 4),
            ("64rows_f32", 64 * 5120 * 4),
            ("256rows_f32", 256 * 5120 * 4),
        ] {
            let bytes = grains(bytes);
            let first = NativeContext::open(Device::First)?;
            let second = NativeContext::open(Device::Second)?;
            let link_to_second = LinkLease::open(&first, &second, bytes, 2)?;
            let link_to_first = LinkLease::open(&second, &first, bytes, 2)?;
            let partial_first =
                MemoryBuffer::allocate(&first, bytes as u64, MemoryKind::DeviceData)?;
            let partial_second =
                MemoryBuffer::allocate(&second, bytes as u64, MemoryKind::DeviceData)?;
            let mut runner_first = DispatchRunner::open_on(NativeContext::open(Device::First)?)?;
            let mut runner_second = DispatchRunner::open_on(NativeContext::open(Device::Second)?)?;
            let mut first_to_second = Vec::with_capacity(TRIALS);
            let mut second_to_first = Vec::with_capacity(TRIALS);
            for trial in 0..(WARMUP + TRIALS) {
                let forward = runner_first.submit(&[copy(
                    link_to_second.seam_va(),
                    partial_first.va(),
                    bytes,
                )])?;
                let backward = runner_second.submit(&[copy(
                    link_to_first.seam_va(),
                    partial_second.va(),
                    bytes,
                )])?;
                if trial >= WARMUP {
                    first_to_second.push(forward);
                    second_to_first.push(backward);
                }
            }
            for (direction, mut times) in [
                ("first_to_second", first_to_second),
                ("second_to_first", second_to_first),
            ] {
                times.sort();
                println!(
                    "exchange shape={label} bytes={bytes} direction={direction} trials={TRIALS} \
                     median_us={:.1} min_us={:.1} max_us={:.1}",
                    times[TRIALS / 2].as_secs_f64() * 1.0e6,
                    times[0].as_secs_f64() * 1.0e6,
                    times[TRIALS - 1].as_secs_f64() * 1.0e6,
                );
            }
            // **Device-side cost without the host round trip**: a chain of exchanges in one
            // submission, each behind a barrier, timed once and divided by the chain length. This is
            // the figure the per-collective gate of ADR-0048 is about; the single submissions above
            // include the host's wake-up.
            const CHAIN: usize = 32;
            let mut chained_forward = Vec::with_capacity(TRIALS);
            let mut chained_backward = Vec::with_capacity(TRIALS);
            for trial in 0..(WARMUP + TRIALS) {
                let forward: Vec<Dispatch> = (0..CHAIN)
                    .map(|_| copy(link_to_second.seam_va(), partial_first.va(), bytes))
                    .collect();
                let total = runner_first.submit(&forward)?;
                if trial >= WARMUP {
                    chained_forward.push(total / CHAIN as u32);
                }
                let backward: Vec<Dispatch> = (0..CHAIN)
                    .map(|_| copy(link_to_first.seam_va(), partial_second.va(), bytes))
                    .collect();
                let total = runner_second.submit(&backward)?;
                if trial >= WARMUP {
                    chained_backward.push(total / CHAIN as u32);
                }
            }
            for (direction, mut times) in [
                ("chained_first_to_second", chained_forward),
                ("chained_second_to_first", chained_backward),
            ] {
                times.sort();
                println!(
                    "exchange shape={label} bytes={bytes} direction={direction} chain={CHAIN} \
                     trials={TRIALS} median_us={:.2} min_us={:.2} max_us={:.2}",
                    times[TRIALS / 2].as_secs_f64() * 1.0e6,
                    times[0].as_secs_f64() * 1.0e6,
                    times[TRIALS - 1].as_secs_f64() * 1.0e6,
                );
            }
        }
        Ok(())
    }

    /// **E3-0, second part: the cost of the cross-card signal that orders an all-reduce.**
    ///
    /// Two threads, one per card. Round `k`: the first card copies a partial into the second card's
    /// seam at slot `k` and hands it over with a barrier-AND signal; the second card waits on that
    /// signal, copies its own partial back at slot `k` and signals; the first card's next round waits
    /// on it. The wall time over `ROUNDS` rounds divided by `ROUNDS` is one round trip, and half of it
    /// is a one-way exchange with its copy, its barrier and its signal. Every signal is armed before
    /// the threads start and each slot is used once, so nothing is reused under a waiting card.
    ///
    /// Run by hand, on both frozen cards, under the card lock:
    /// `cargo test -p tenta-backend-amd --features amd -- --ignored
    /// two_cards_ping_pong_latency --nocapture`
    #[test]
    #[ignore = "needs both cards: measures the cross-card signal, run by hand under the card lock"]
    fn two_cards_ping_pong_latency() -> io::Result<()> {
        use crate::discovery::Device;
        use crate::kernels::qwen::DispatchRunner;
        const ROUNDS: usize = 64;
        const REPEATS: usize = 5;
        let bytes = grains(8 * 5120 * 4);
        let mut round_trips = Vec::with_capacity(REPEATS);
        for _ in 0..REPEATS {
            let first = NativeContext::open(Device::First)?;
            let second = NativeContext::open(Device::Second)?;
            let mut to_second = LinkLease::open(&first, &second, bytes, ROUNDS)?;
            let mut to_first = LinkLease::open(&second, &first, bytes, ROUNDS)?;
            for round in 0..ROUNDS {
                to_second.arm(round)?;
                to_first.arm(round)?;
            }
            let to_second_plan = to_second.plan();
            let to_first_plan = to_first.plan();
            let partial_first =
                MemoryBuffer::allocate(&first, bytes as u64, MemoryKind::DeviceData)?;
            let partial_second =
                MemoryBuffer::allocate(&second, bytes as u64, MemoryKind::DeviceData)?;
            // Each thread opens its own card context and runner; only plain values cross into them.
            let (ranges_to_second, signals_to_second) = (
                to_second_plan.ranges.clone(),
                to_second_plan.signals.clone(),
            );
            let (ranges_to_first, signals_to_first) =
                (to_first_plan.ranges.clone(), to_first_plan.signals.clone());
            let partial_first_va = partial_first.va();
            let partial_second_va = partial_second.va();
            let started = std::time::Instant::now();
            // The first card hands over `ranges_to_second` with `signals_to_second` and waits on
            // `signals_to_first`; the second card is the mirror image.
            let first_gate = signals_to_first.clone();
            let second_gate = signals_to_second.clone();
            std::thread::scope(|scope| -> io::Result<()> {
                let first_side = scope.spawn(move || -> io::Result<()> {
                    let mut runner = DispatchRunner::open_on(NativeContext::open(Device::First)?)?;
                    for round in 0..ROUNDS {
                        if round > 0 {
                            runner.gate_next(first_gate[round - 1]);
                        }
                        runner.handoff_from(Handoff {
                            range: ranges_to_second[round].clone(),
                            signal: signals_to_second[round],
                            on_commit: Box::new(|_| {}),
                        });
                        runner.submit(&[copy(
                            ranges_to_second[round].start,
                            partial_first_va,
                            bytes,
                        )])?;
                    }
                    Ok(())
                });
                let second_side = scope.spawn(move || -> io::Result<()> {
                    let mut runner = DispatchRunner::open_on(NativeContext::open(Device::Second)?)?;
                    for round in 0..ROUNDS {
                        runner.gate_next(second_gate[round]);
                        runner.handoff_from(Handoff {
                            range: ranges_to_first[round].clone(),
                            signal: signals_to_first[round],
                            on_commit: Box::new(|_| {}),
                        });
                        runner.submit(&[copy(
                            ranges_to_first[round].start,
                            partial_second_va,
                            bytes,
                        )])?;
                    }
                    Ok(())
                });
                first_side
                    .join()
                    .map_err(|_| io::Error::other("the first card's thread panicked"))??;
                second_side
                    .join()
                    .map_err(|_| io::Error::other("the second card's thread panicked"))??;
                Ok(())
            })?;
            round_trips.push(started.elapsed() / ROUNDS as u32);
        }
        round_trips.sort();
        println!(
            "pingpong bytes={bytes} rounds={ROUNDS} repeats={REPEATS} \
             round_trip_median_us={:.2} one_way_median_us={:.2} round_trip_min_us={:.2} \
             round_trip_max_us={:.2}",
            round_trips[REPEATS / 2].as_secs_f64() * 1.0e6,
            round_trips[REPEATS / 2].as_secs_f64() * 0.5e6,
            round_trips[0].as_secs_f64() * 1.0e6,
            round_trips[REPEATS - 1].as_secs_f64() * 1.0e6,
        );
        Ok(())
    }

    /// **E3-1: a product over half the rows of an interleaved plane is those rows of the whole product.**
    ///
    /// The row split of tensor parallelism takes no new kernel if the product of one half of the row
    /// groups, with the weights moved to the half and the output moved to its columns at the whole
    /// plane's row stride, gives the whole product's bits for those rows. A Q4 plane of 512 rows by
    /// 4096 columns, sixteen tokens: the whole product against two half-row dispatches.
    ///
    /// Run by hand under the card lock:
    /// `cargo test -p tenta-backend-amd --features amd -- --ignored
    /// a_row_split_product_equals_the_whole_product --nocapture`
    #[test]
    #[ignore = "needs a card: runs the matrix product, run by hand under the card lock"]
    fn a_row_split_product_equals_the_whole_product() -> io::Result<()> {
        use crate::discovery::Device;
        use crate::kernels::product::{Product, matrix_product_admitted};
        use crate::kernels::qwen::DispatchRunner;
        use crate::kernels::resident::{Kind, row_major};
        const ROWS: usize = 512;
        const COLUMNS: usize = 4096;
        const TOKENS: usize = 16;
        let mut plane = row_major(0, ROWS, COLUMNS, Kind::Q4);
        plane.group_shift = 5;
        plane.groups = ROWS / 32;
        let block = plane.block_bytes;
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut weights = vec![0u8; plane.bytes];
        for byte in &mut weights {
            *byte = (next() >> 24) as u8;
        }
        // A small half-precision scale at the head of every block, so no product is a NaN.
        for chunk in weights.chunks_mut(block) {
            chunk[0..2].copy_from_slice(&0x211e_u16.to_le_bytes());
            chunk[2..4].copy_from_slice(&0x211e_u16.to_le_bytes());
        }
        let patterns = [0x2e66_u16, 0x3066, 0xae66, 0x2c00, 0xac00, 0x2a66];
        let mut activation = Vec::with_capacity(TOKENS * COLUMNS * 2);
        for _ in 0..TOKENS * COLUMNS {
            activation.extend_from_slice(&patterns[(next() % 6) as usize].to_le_bytes());
        }
        let context = NativeContext::open(Device::First)?;
        let mut weight_buffer =
            MemoryBuffer::allocate(&context, plane.bytes as u64, MemoryKind::DeviceData)?;
        weight_buffer.write(0, &weights)?;
        let mut activation_buffer =
            MemoryBuffer::allocate(&context, activation.len() as u64, MemoryKind::DeviceData)?;
        activation_buffer.write(0, &activation)?;
        let out_bytes = (TOKENS * ROWS * 4) as u64;
        let whole = MemoryBuffer::allocate(&context, out_bytes, MemoryKind::DeviceData)?;
        let split = MemoryBuffer::allocate(&context, out_bytes, MemoryKind::DeviceData)?;
        let product = |output: u64| Product {
            plane,
            weights: weight_buffer.va(),
            scales: 0,
            output,
            activation: activation_buffer.va(),
            tokens: TOKENS,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        };
        let full = matrix_product_admitted(product(whole.va()));
        let mut runner = DispatchRunner::open_on(NativeContext::open(Device::First)?)?;
        runner.submit(std::slice::from_ref(&full))?;
        let half_rows = ROWS / 2;
        let half_bytes = plane.bytes / 2;
        let mut halves = Vec::new();
        for half in 0..2usize {
            let mut dispatch = matrix_product_admitted(product(split.va()));
            dispatch.workgroups /= 2;
            for (offset, value) in &mut dispatch.arguments {
                match *offset {
                    0 => *value += (half * half_rows * 4) as u64,
                    8 => *value += (half * half_bytes) as u64,
                    _ => {}
                }
            }
            halves.push(dispatch);
        }
        runner.submit(&halves)?;
        let whole_rows = whole.read_f32(0, TOKENS * ROWS)?;
        let split_rows = split.read_f32(0, TOKENS * ROWS)?;
        let mismatches = whole_rows
            .iter()
            .zip(&split_rows)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let zeros = split_rows.iter().filter(|value| **value == 0.0).count();
        println!(
            "rowsplit rows={ROWS} columns={COLUMNS} tokens={TOKENS} elements={} mismatches={mismatches} \
             zeros_in_split={zeros}",
            whole_rows.len()
        );
        assert_eq!(mismatches, 0, "the split product is not the whole product");
        assert!(
            zeros < whole_rows.len() / 2,
            "the split output is mostly unwritten"
        );
        Ok(())
    }

    /// **E3-1: what a half of a product costs against the whole**, at the shapes of a 4096-wide dense
    /// layer: the row half of the gate (14336 rows), the contraction half of the output (4096 by
    /// 4096) and of the down (4096 by 14336). Sixteen tokens, Q4, row-major planes; thirty-two
    /// dispatches in one submission each, the total divided by thirty-two.
    ///
    /// Run by hand under the card lock:
    /// `cargo test -p tenta-backend-amd --features amd -- --ignored
    /// half_products_cost_what_their_bytes_cost --nocapture`
    #[test]
    #[ignore = "needs a card: times matrix products, run by hand under the card lock"]
    fn half_products_cost_what_their_bytes_cost() -> io::Result<()> {
        use crate::discovery::Device;
        use crate::kernels::product::{Product, matrix_product_admitted};
        use crate::kernels::qwen::DispatchRunner;
        use crate::kernels::resident::{Kind, row_major};
        const TOKENS: usize = 16;
        const CHAIN: usize = 32;
        let context = NativeContext::open(Device::First)?;
        let mut runner = DispatchRunner::open_on(NativeContext::open(Device::First)?)?;
        // Every dispatch of the chain reads weights of its own, so the run streams from the card's
        // memory and not from its cache.
        let widest = 14_336 * 4_096 / 256 * 144 * CHAIN;
        let mut weights = MemoryBuffer::allocate(&context, widest as u64, MemoryKind::DeviceData)?;
        weights.write(0, &vec![0x5a_u8; widest])?;
        let mut activation = MemoryBuffer::allocate(
            &context,
            (TOKENS * 14_336 * 2) as u64,
            MemoryKind::DeviceData,
        )?;
        activation.write(0, &vec![0x66_u8; TOKENS * 14_336 * 2])?;
        let output = MemoryBuffer::allocate(
            &context,
            (TOKENS * 14_336 * 4) as u64,
            MemoryKind::DeviceData,
        )?;
        let mut time = |rows: usize, columns: usize| -> io::Result<(f64, usize)> {
            let plane = row_major(0, rows, columns, Kind::Q4);
            let dispatch = matrix_product_admitted(Product {
                plane,
                weights: weights.va(),
                scales: 0,
                output: output.va(),
                activation: activation.va(),
                tokens: TOKENS,
                residual: 0,
                accumulate: false,
                narrow_long: false,
            });
            let chain: Vec<Dispatch> = (0..CHAIN)
                .map(|index| {
                    let mut next = dispatch.clone();
                    for (offset, value) in &mut next.arguments {
                        if *offset == 8 {
                            *value += (index * plane.bytes) as u64;
                        }
                    }
                    next
                })
                .collect();
            let mut best = f64::MAX;
            for _ in 0..12 {
                let total = runner.submit(&chain)?;
                best = best.min(total.as_secs_f64() / CHAIN as f64 * 1.0e6);
            }
            Ok((best, plane.bytes))
        };
        for (name, rows, columns) in [
            ("gate", 14_336, 4_096),
            ("output", 4_096, 4_096),
            ("down", 4_096, 14_336),
        ] {
            let (whole, bytes) = time(rows, columns)?;
            let (row_half, row_bytes) = time(rows / 2, columns)?;
            let (k_half, k_bytes) = time(rows, columns / 2)?;
            println!(
                "halfcost {name} whole_us={whole:.1} ({:.0} GB/s) row_half_us={row_half:.1} ({:.0} GB/s) \
                 k_half_us={k_half:.1} ({:.0} GB/s)",
                bytes as f64 / whole / 1.0e3,
                row_bytes as f64 / row_half / 1.0e3,
                k_bytes as f64 / k_half / 1.0e3,
            );
        }
        Ok(())
    }

    /// **E3-0, step 2: an all-reduce of two partials, symmetric on both cards.**
    ///
    /// Each card holds a partial of 8 rows by 5120 features in f32. Each card copies its partial into
    /// the other card's seam behind a handoff, then adds the partial it received to its own with
    /// `ElementwiseOp::Add`, after the other card's handoff. The two sums must have identical bits on
    /// both cards, and the host's f32 sum of the two partials must equal them bit for bit: float
    /// addition of two operands is commutative, so this holds for any order of the two cards.
    ///
    /// Run by hand under the card lock:
    /// `cargo test -p tenta-backend-amd --features amd -- --ignored
    /// two_cards_all_reduce_is_symmetric --nocapture`
    #[test]
    #[ignore = "needs both cards: runs the all-reduce on the card, run by hand under the card lock"]
    fn two_cards_all_reduce_is_symmetric() -> io::Result<()> {
        use crate::discovery::Device;
        use crate::kernels::qwen::{DispatchRunner, ElementwiseOp, elementwise_flat};
        let elements = 8 * 5120;
        let bytes = elements * 4;
        let first = NativeContext::open(Device::First)?;
        let second = NativeContext::open(Device::Second)?;
        let mut to_second = LinkLease::open(&first, &second, bytes, 1)?;
        let mut to_first = LinkLease::open(&second, &first, bytes, 1)?;
        to_second.arm(0)?;
        to_first.arm(0)?;
        let plan_second = to_second.plan();
        let plan_first = to_first.plan();
        let mut partial_first =
            MemoryBuffer::allocate(&first, bytes as u64, MemoryKind::DeviceData)?;
        let mut partial_second =
            MemoryBuffer::allocate(&second, bytes as u64, MemoryKind::DeviceData)?;
        let sum_first = MemoryBuffer::allocate(&first, bytes as u64, MemoryKind::DeviceData)?;
        let sum_second = MemoryBuffer::allocate(&second, bytes as u64, MemoryKind::DeviceData)?;
        let values_first: Vec<f32> = (0..elements)
            .map(|i| (i as f32 * 0.37).sin() * 3.0 + 0.001 * i as f32)
            .collect();
        let values_second: Vec<f32> = (0..elements)
            .map(|i| (i as f32 * 0.91).cos() * 2.0 - 0.0007 * i as f32)
            .collect();
        partial_first.write_f32(0, &values_first)?;
        partial_second.write_f32(0, &values_second)?;
        let add = |output: u64, a: u64, b: u64| Dispatch {
            program: Program::Elementwise,
            workgroups: elements.div_ceil(256) as u32,
            barrier: true,
            arguments: elementwise_flat(output, a, b, 0, elements, ElementwiseOp::Add),
        };
        let mut runner_first = DispatchRunner::open_on(NativeContext::open(Device::First)?)?;
        let mut runner_second = DispatchRunner::open_on(NativeContext::open(Device::Second)?)?;
        // First card: send its partial, then add the one that arrives in its own seam.
        runner_first.handoff_from(Handoff {
            range: plan_second.ranges[0].clone(),
            signal: plan_second.signals[0],
            on_commit: Box::new(|_| {}),
        });
        runner_first.enqueue_at(
            &[copy(plan_second.ranges[0].start, partial_first.va(), bytes)],
            0,
            false,
        )?;
        runner_first.gate_next(plan_first.signals[0]);
        let last_first = runner_first.enqueue_at(
            &[add(
                sum_first.va(),
                partial_first.va(),
                plan_first.ranges[0].start,
            )],
            1,
            true,
        )?;
        // Second card: the mirror image.
        runner_second.handoff_from(Handoff {
            range: plan_first.ranges[0].clone(),
            signal: plan_first.signals[0],
            on_commit: Box::new(|_| {}),
        });
        runner_second.enqueue_at(
            &[copy(plan_first.ranges[0].start, partial_second.va(), bytes)],
            0,
            false,
        )?;
        runner_second.gate_next(plan_second.signals[0]);
        let last_second = runner_second.enqueue_at(
            &[add(
                sum_second.va(),
                partial_second.va(),
                plan_second.ranges[0].start,
            )],
            1,
            true,
        )?;
        runner_first.wait_enqueued(last_first, std::time::Duration::from_secs(60))?;
        runner_second.wait_enqueued(last_second, std::time::Duration::from_secs(60))?;
        let first_sum = sum_first.read_f32(0, elements)?;
        let second_sum = sum_second.read_f32(0, elements)?;
        let host: Vec<f32> = values_first
            .iter()
            .zip(&values_second)
            .map(|(a, b)| a + b)
            .collect();
        let differ = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        };
        let card_mismatches = differ(&first_sum, &second_sum);
        let host_mismatches = differ(&first_sum, &host);
        println!(
            "allreduce elements={elements} card_mismatches={card_mismatches} \
             host_mismatches={host_mismatches}"
        );
        assert_eq!(card_mismatches, 0, "the two cards disagree on the sum");
        assert_eq!(
            host_mismatches, 0,
            "the device sum is not the host's f32 sum"
        );
        Ok(())
    }

    /// **E3-0, device-side chain: the cross-card round trip with no host wait between rounds.**
    ///
    /// One host thread enqueues every round on both cards without waiting: round `k` on the first
    /// card copies its partial into the second card's seam at slot `k` behind a handoff, the second
    /// card's round `k` waits on that handoff by a barrier packet and copies back, and the first
    /// card's round `k+1` waits on the second card's round `k`. Only the last round of each card
    /// carries a completion signal, which the host waits for once. The wall time over `ROUNDS` divided
    /// by `ROUNDS` is the device-side round trip; half of it is one way.
    ///
    /// Run by hand under the card lock:
    /// `cargo test -p tenta-backend-amd --features amd -- --ignored
    /// two_cards_device_chain_latency --nocapture`
    #[test]
    #[ignore = "needs both cards: measures the device-side chain, run by hand under the card lock"]
    fn two_cards_device_chain_latency() -> io::Result<()> {
        use crate::discovery::Device;
        use crate::kernels::qwen::DispatchRunner;
        const ROUNDS: usize = 256;
        const REPEATS: usize = 5;
        let bytes = grains(8 * 5120 * 4);
        let mut round_trips = Vec::with_capacity(REPEATS);
        for _ in 0..REPEATS {
            let first = NativeContext::open(Device::First)?;
            let second = NativeContext::open(Device::Second)?;
            let mut to_second = LinkLease::open(&first, &second, bytes, ROUNDS)?;
            let mut to_first = LinkLease::open(&second, &first, bytes, ROUNDS)?;
            for round in 0..ROUNDS {
                to_second.arm(round)?;
                to_first.arm(round)?;
            }
            let to_second_plan = to_second.plan();
            let to_first_plan = to_first.plan();
            let partial_first =
                MemoryBuffer::allocate(&first, bytes as u64, MemoryKind::DeviceData)?;
            let partial_second =
                MemoryBuffer::allocate(&second, bytes as u64, MemoryKind::DeviceData)?;
            let mut runner_first = DispatchRunner::open_on(NativeContext::open(Device::First)?)?;
            let mut runner_second = DispatchRunner::open_on(NativeContext::open(Device::Second)?)?;
            let started = std::time::Instant::now();
            let mut last_first = 0;
            let mut last_second = 0;
            for round in 0..ROUNDS {
                if round > 0 {
                    runner_first.gate_next(to_first_plan.signals[round - 1]);
                }
                runner_first.handoff_from(Handoff {
                    range: to_second_plan.ranges[round].clone(),
                    signal: to_second_plan.signals[round],
                    on_commit: Box::new(|_| {}),
                });
                last_first = runner_first.enqueue_at(
                    &[copy(
                        to_second_plan.ranges[round].start,
                        partial_first.va(),
                        bytes,
                    )],
                    round,
                    round + 1 == ROUNDS,
                )?;
                runner_second.gate_next(to_second_plan.signals[round]);
                runner_second.handoff_from(Handoff {
                    range: to_first_plan.ranges[round].clone(),
                    signal: to_first_plan.signals[round],
                    on_commit: Box::new(|_| {}),
                });
                last_second = runner_second.enqueue_at(
                    &[copy(
                        to_first_plan.ranges[round].start,
                        partial_second.va(),
                        bytes,
                    )],
                    round,
                    round + 1 == ROUNDS,
                )?;
            }
            runner_first.wait_enqueued(last_first, std::time::Duration::from_secs(60))?;
            runner_second.wait_enqueued(last_second, std::time::Duration::from_secs(60))?;
            round_trips.push(started.elapsed() / ROUNDS as u32);
        }
        round_trips.sort();
        println!(
            "devicechain bytes={bytes} rounds={ROUNDS} repeats={REPEATS} \
             round_trip_median_us={:.2} one_way_median_us={:.2} round_trip_min_us={:.2} \
             round_trip_max_us={:.2}",
            round_trips[REPEATS / 2].as_secs_f64() * 1.0e6,
            round_trips[REPEATS / 2].as_secs_f64() * 0.5e6,
            round_trips[0].as_secs_f64() * 1.0e6,
            round_trips[REPEATS - 1].as_secs_f64() * 1.0e6,
        );
        Ok(())
    }
}
