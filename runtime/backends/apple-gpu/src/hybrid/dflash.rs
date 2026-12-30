// =============================================================================
// File: dflash.rs
// Description: The DFlash block-diffusion drafter on the hybrid Metal engine (TF-P02-096 S4b): the drafter's resident Q8 image, each seat's ring of half keys and values of the target's captured features, the append that follows every target pass, and the draft pass that proposes a block of tokens in one forward.
// Example: engine.attach_dflash_image(&device, &image_bytes, &shape)?;
// =============================================================================

//! **What the drafter computes** is specified in `tenta_backend_amd::kernels::dflash` (the
//! publisher's DFlash speculator, read from its own definition) and ported here without changing
//! a step:
//!
//! 1. *Context.* For every position the target folds, the residual stream after each of the
//!    target layers the drafter names is captured inside the pass; the five are projected (each by
//!    its own columns of the context projection, summed), RMS-normalised, projected once more into
//!    each drafter layer's key and value; the key takes the layer's key norm and the rotary at the
//!    position. They are appended, as halves, to the seat's ring.
//! 2. *Draft.* A block of `block_size` rows at positions `P .. P + block_size`: the last committed
//!    token (not yet fed) then mask tokens, embedded by the target's own table. Each layer is a
//!    pre-norm transformer layer whose mixer and MLP are each wrapped in a two-tap convolution with
//!    per-token coefficients; its attention is non-causal over the ring within `radius` (a drafter whose layers
//!    name their own windows, Gemma 4's: a sliding layer causal within its window, a full layer over the whole
//!    ring, and no convolutions). The output
//!    norm and the **target's** head give one row of logits per proposal row, read greedily.
//!
//! **A seat's ring is a window.** Logical position `p` lives at physical `p - base`; when a write
//! would pass the end the newest [`DFLASH_KEPT`] positions before it move to the front and `base` moves.
//! Every mask the attention applies is a distance, which the shift preserves.
//!
//! Nothing here is exact: the target's verify decides every token, so a wrong or stale draft can
//! only cost speed. The products run on the matrix units at half precision.

use super::*;
use crate::shape::{PickRecord, PickShape};
use tenta_execution_artifact::{
    DFlashEncoding, DFlashLayout, DFlashMatrix, DFlashShape, DFlashVector,
};

pub(crate) use crate::dspine::{DFLASH_KEPT, DFLASH_POOL_RINGS, DFLASH_RING, dflash_pool_rings};

/// The drafter's resident image on the device and its shape.
pub(crate) struct DflashWeights {
    store: WeightStore,
    shape: DFlashShape,
    layout: DFlashLayout,
    /// A DFlash 2 drafter's candidate-selector codebooks, `BF16 [vocabulary, rank]` each, the
    /// image's host part: the path walk reads them here and the card never does.
    codebooks: Option<Codebooks>,
}

/// **Where a DFlash 2 drafter's codebooks are read from**: in place in the sealed drafter's arena (the store's, the image's
/// own byte ranges, on unified memory the host's too), or a copy where the image was not read in place (the memory
/// contract's C5: no second copy of what the image already holds, 254,279,680 B for Inco's DFlash 2 of the 27B, rank 256).
enum Codebooks {
    /// The predecessor's and the successor's byte ranges in the image, past the store's base.
    InPlace(std::ops::Range<usize>, std::ops::Range<usize>),
    /// Copies of both.
    Copied(Vec<u8>, Vec<u8>),
}

/// Where the card part of the image lives (a DFlash or a DSpine drafter's): a buffer of its own, or the sealed drafter model's arena
/// itself, read in place from `base` and held (with the drafter's record) by a reference count, so the
/// card holds the weights once whichever of the two lets go first.
pub(super) enum WeightStore {
    Owned(MetalBuffer),
    Shared {
        arena: std::sync::Arc<
            tenta_pool_runtime::weights::StreamArena<crate::platform::PlatformBuffer>,
        >,
        base: usize,
    },
}

impl WeightStore {
    /// The buffer and the offset the image's card part starts at in it.
    pub(super) fn buffer(&self) -> (&MetalBuffer, usize) {
        match self {
            Self::Owned(buffer) => (buffer, 0),
            Self::Shared { arena, base } => (arena.resident().metal(), *base),
        }
    }
}

/// What a drafter's image (a DFlash or a DSpine one) is read from.
pub(crate) enum DflashImage<'a> {
    /// Bytes the card part is copied out of.
    Bytes(&'a [u8]),
    /// The sealed drafter model's arena and the `(offset, length)` of the image in it.
    Shared(
        &'a std::sync::Arc<
            tenta_pool_runtime::weights::StreamArena<crate::platform::PlatformBuffer>,
        >,
        (usize, usize),
    ),
}

/// The candidates a selector rescores for each proposal row, and the selector's greedy walk over them: the shared
/// definition every backend reads (a NaN or a negative infinity never wins, and a row with no candidate stops its path).
use tenta_pool_runtime::selector::{DrawnDrafts, SELECTOR_TOP_K, walk_paths_drawn};

impl DflashWeights {
    /// **Builds the drafter's weights from its image's bytes**: the part the card computes with is
    /// copied into one buffer.
    pub(crate) fn from_image(
        device: &MetalDevice,
        widths: &DrafterWidths,
        source: DflashImage<'_>,
        declared: &DFlashShape,
        projections: DFlashEncoding,
    ) -> AppleResult<Self> {
        let image: &[u8] = match &source {
            DflashImage::Bytes(bytes) => bytes,
            DflashImage::Shared(arena, (offset, length)) => arena
                .bytes(*offset as u64, *length as u64)
                .ok_or(AppleRefusal::OutOfRange)?,
        };
        // the projections as the image keeps them: interleaved `Q8_0`, or a GGUF drafter's `Q4_K` blocks row-major
        let layout = DFlashLayout::with_projections(declared, projections)
            .map_err(|error| malformed(error.to_string()))?;
        if let Some(selector) = declared.selector
            && selector.top_k != SELECTOR_TOP_K
        {
            return Err(AppleRefusal::NotComputed(
                "the Metal DFlash selector rescores sixteen candidates".to_owned(),
            ));
        }
        if declared.model_dim != widths.hidden
            || declared.vocabulary as usize != widths.vocabulary
            || declared.kv_width() > 4096
            // the drafter's attention reads heads of at most 128
            || declared.head_dim > crate::kernels::DFLASH_WIDTH_MOST as usize
            || declared.kv_heads == 0
            || !declared.heads.is_multiple_of(declared.kv_heads)
            || declared.block_size < 2
            || !declared.block_size.is_power_of_two()
        {
            return Err(malformed(
                "the DFlash image was cut for another model shape".to_owned(),
            ));
        }
        let bytes = layout.device_bytes();
        if image.len() < layout.total_bytes() {
            return Err(malformed(format!(
                "the DFlash image holds {} bytes and its layout needs {bytes}",
                image.len()
            )));
        }
        // The sealed arena is read in place when it is one buffer and the image starts on a word;
        // anything else is copied, as an image of bytes always is.
        let store = match source {
            DflashImage::Shared(arena, (offset, _))
                if arena.stream().is_none() && offset.is_multiple_of(4) =>
            {
                WeightStore::Shared {
                    arena: std::sync::Arc::clone(arena),
                    base: offset,
                }
            }
            _ => {
                let mut buffer =
                    device.allocate_as(crate::device::HeldAs::Weights, bytes.max(4))?;
                buffer.as_bytes_mut()[..bytes].copy_from_slice(&image[..bytes]);
                WeightStore::Owned(buffer)
            }
        };
        let codebooks = if declared.selector.is_some() {
            let range = |kind| -> AppleResult<std::ops::Range<usize>> {
                let placed = layout
                    .placed_table(kind)
                    .map_err(|error| malformed(error.to_string()))?;
                let range = placed.offset..placed.offset + placed.bytes();
                image.get(range.clone()).ok_or(AppleRefusal::OutOfRange)?;
                Ok(range)
            };
            let predecessor = range(tenta_execution_artifact::DFlashTable::PredecessorCodebook)?;
            let successor = range(tenta_execution_artifact::DFlashTable::SuccessorCodebook)?;
            Some(match &store {
                WeightStore::Shared { .. } => Codebooks::InPlace(predecessor, successor),
                WeightStore::Owned(_) => {
                    Codebooks::Copied(image[predecessor].to_vec(), image[successor].to_vec())
                }
            })
        } else {
            None
        };
        Ok(Self {
            store,
            shape: declared.clone(),
            layout,
            codebooks,
        })
    }

    /// The selector's two codebooks, read in place where the image is, else the copies.
    fn codebooks(&self) -> Option<(&[u8], &[u8])> {
        match self.codebooks.as_ref()? {
            Codebooks::Copied(predecessor, successor) => Some((predecessor, successor)),
            Codebooks::InPlace(predecessor, successor) => {
                let WeightStore::Shared { arena, base } = &self.store else {
                    return None;
                };
                let read = |range: &std::ops::Range<usize>| {
                    arena.bytes((base + range.start) as u64, range.len() as u64)
                };
                Some((read(predecessor)?, read(successor)?))
            }
        }
    }

    fn matrix(&self, kind: DFlashMatrix, index: usize) -> AppleResult<Product<'_>> {
        let placed = self
            .layout
            .placed_matrix(kind, index)
            .map_err(|error| malformed(error.to_string()))?;
        let (buffer, base) = self.store.buffer();
        // a matrix's own encoding: interleaved `Q8_0` steps in groups of 32 rows, or `Q4_K` blocks a row at a time
        let (format, shift) = match placed.encoding {
            DFlashEncoding::Q8_0 => (BlockFormat::Q8Step, 5),
            DFlashEncoding::Q4K => (BlockFormat::Q4K, 0),
        };
        Ok(Product {
            view: MetalView::new(buffer, base + placed.offset, placed.bytes())?,
            format,
            shift,
            rows: narrow(placed.rows, "drafter rows")?,
            columns: narrow(placed.columns, "drafter columns")?,
        })
    }

    fn vector(&self, kind: DFlashVector, index: usize) -> AppleResult<MetalView<'_>> {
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
}

/// A matrix of the image as a view with its encoding and geometry.
struct Product<'w> {
    view: MetalView<'w>,
    format: BlockFormat,
    /// The rows a step group holds, as a power of two ([`GemvShape::with_group_shift`]).
    shift: u32,
    rows: u32,
    columns: u32,
}

/// The drafter and its seats, attached to an engine.
pub(crate) struct DflashState {
    /// **A follow committed behind a pipelined prompt's pass and not yet waited for** (2026-12-17): its command buffers
    /// read the rings, the follow's own buffers, the capture and the weights, so it is settled
    /// ([`DflashDrive::dflash_settle`]) before any of them is written by the host, taken into another set, grown or
    /// dropped. The first field, so a state dropped with one in flight waits for it before anything it reads goes.
    follow_flight: Option<crate::device::MetalInFlight>,
    /// **The seats the follow in flight writes** (its rows' seats and the seats whose rings it slides): only their contexts
    /// are unknown where it fails (the review of 9869e6691, its third High).
    follow_seats: Vec<usize>,
    /// **The capture the follow in flight reads**, held here until it is settled: the target's scratch never drops or
    /// reuses it while the device reads it.
    follow_capture: Option<MetalBuffer>,
    /// **The second capture** ([`DrafterHost::drafter_follows_behind`]): the target's scratch takes it while the follow in
    /// flight holds the other, and a settled follow's capture becomes the spare.
    capture_spare: Option<MetalBuffer>,
    /// **Follows are committed behind the passes, not waited for** (a pipelined prompt, [`DflashDrive::dflash_follow_behind`]):
    /// no ring is made or reclaimed then (a seat with none is not followed), since passes that read the target's cache are
    /// on the device.
    behind: bool,
    weights: DflashWeights,
    /// Per drafter layer: the pool's rings, `rings` of them, `DFLASH_RING` rows of the key-value width
    /// each; a seat's ring is the one it holds ([`Self::ring_of`]).
    keys: Vec<MetalBuffer>,
    values: Vec<MetalBuffer>,
    /// Positions a seat's ring holds, and the newest a slide keeps.
    ring: usize,
    kept: usize,
    /// **The rings as Ring records of the shared table** (ADR-0069 step 4, `tenta_pool_runtime::PoolRecords`): which seat
    /// holds which ring (taken at its first followed pass, given back with its context; a seat that holds none is not
    /// followed and drafts nothing), the free rings in take order, the pass clock and the one reclaim policy. A slot
    /// below `rings_cut` holds memory ([`note_rings_cut`]).
    rings_table: tenta_pool_runtime::PoolRecords,
    /// **The rings cut, and the most the pool may cut** (`dflash_pool_rings`): every ring at attach,
    /// or under `OneBudget(P)` one, the others cut and charged as records when a seat needs one (the
    /// memory plan's S4b).
    rings_cut: usize,
    ring_cap: usize,
    /// Where a slide's kept rows wait between their two copies.
    stage: Option<MetalBuffer>,
    /// How many positions of each seat hold drafter keys, or `None` when the seat's context is
    /// unknown (a pass wrote its target keys and not these).
    held: Vec<Option<usize>>,
    /// The logical position each seat's physical zero holds.
    base: Vec<usize>,
    /// **What the target's last pass chose after each row of each seat**, `(position, token)`: a
    /// request's next anchor is the token its last committed row chose, picked or drawn, which is how a
    /// round of seats drafts in one pass before they ask.
    selected: Vec<Vec<(usize, u32)>>,
    /// A draft made ahead for a seat: where it stands, its anchor and the proposals.
    prefetched: Vec<Option<(usize, u32, Vec<u32>)>>,
    /// **The draw each seat drafts under** and its last walk's records (ABI 46), of a drafter that selects its paths.
    drawn: DrawnDrafts,
    /// Whether a seat has asked for a draft lately, and the drafts made since it last asked.
    drafting: Vec<bool>,
    quiet: Vec<usize>,
    /// **The follows planned and not yet run** ([`DflashPending`]): `held` already counts them.
    pending: DflashPending,
    /// **Where the prompt of each seat's last prefill call ends** (ABI 48, [`DflashDrive::dflash_note_prompt_end`]): a
    /// row a follow plans below the ring's window at that end is one no draft reads ([`DflashPending`]'s `unread`).
    prompt_ends: Vec<Option<usize>>,
    /// **Each seat's feed note** (`tenta_pool_runtime::draft_contexts::FeedNote`, the shared idle rule AMD's drafters keep):
    /// asked since its last pass, and the decode passes in a row it asked no draft. A seat held plain
    /// [`tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES`] decode passes is let go
    /// ([`DflashDrive::dflash_note_pass`]), so a pass of seats every one of which is let go captures nothing.
    feed: Vec<tenta_pool_runtime::draft_contexts::FeedNote>,
    /// **The seats the host's gate let go** (ABI 86's `let_go_drafting`, [`DflashDrive::dflash_let_go`]): none is drafted,
    /// asked or made ahead, alone or in another seat's pass, until its next request starts (a run from position zero, a
    /// reset).
    let_go: Vec<bool>,
    /// **How many of each seat's last tokens lie in the vocabulary's part in a row**
    /// ([`tenta_pool_runtime::draft_vocabulary`], [`DflashDrive::dflash_note_text`]).
    inside: Vec<usize>,
    /// The rows short passes captured for the planned follows ([`DFLASH_STASH_ROWS`] a target
    /// layer), cut at the first such pass; `None` before it and while a pass holds it.
    stash: Option<MetalBuffer>,
    /// Tests: every follow runs at once, as before the stash.
    stash_off: bool,
    /// Tests (diagnostic): what a pass's drafter work is cut to, so its parts can be timed apart ([`DflashCost`]).
    #[cfg(test)]
    pub(crate) cost: DflashCost,
    /// **The follow's and the draft pass's own buffers, kept from pass to pass** (in the order of
    /// `crate::dspine::dflash_follow_buffer_bytes` and `dflash_draft_buffer_bytes`): a pass takes each role's buffer
    /// where it is large enough and cuts a larger one where it is not, so a round allocates nothing once its widest
    /// pass has run. Every role is written before it is read, so a kept buffer's earlier contents move no bit.
    pass_buffers: [Vec<Option<MetalBuffer>>; 2],
    /// What the last context follow read and held (the captured rows first, then its own buffers) and what the
    /// last draft pass held, a buffer each (tests).
    #[cfg(test)]
    pub(crate) made: [Vec<u64>; 2],
    /// The rows follows skipped as read by no draft (tests, ABI 48).
    #[cfg(test)]
    pub(crate) skipped: usize,
}

impl DflashState {
    /// Whether a pass captures the drafter's taps (tests may cut it, [`DflashCost::Nothing`]).
    #[cfg(test)]
    fn captures(&self) -> bool {
        self.cost != DflashCost::Nothing
    }

    #[cfg(not(test))]
    #[allow(clippy::unused_self)]
    const fn captures(&self) -> bool {
        true
    }

    /// **Whether a run of `seat`'s from `first` feeds the drafter** (the shared idle rule,
    /// `tenta_pool_runtime::draft_contexts::feeds_drafter`): a run from zero starts a context, any other continues one only
    /// while the seat holds it and has not been let go.
    pub(crate) fn feeds(&self, seat: usize, first: usize) -> bool {
        first == 0
            || tenta_pool_runtime::draft_contexts::feeds_drafter(
                &self.feed,
                seat,
                self.held_at(seat),
            )
    }

    /// Tests: whether a draft made ahead for `seat` is kept.
    #[cfg(test)]
    pub(crate) fn has_prefetched(&self, seat: usize) -> bool {
        self.prefetched.get(seat).is_some_and(Option::is_some)
    }

    /// Positions of `seat`'s context the drafter holds (planned follows counted), `None` unknown.
    pub(crate) fn held_at(&self, seat: usize) -> Option<usize> {
        self.held.get(seat).copied().flatten()
    }

    /// `seat`'s context is unknown from here: it drafts nothing until it starts again.
    pub(crate) fn forget(&mut self, seat: usize) {
        if let Some(held) = self.held.get_mut(seat) {
            *held = None;
        }
    }

    /// The ring `seat` holds, if any.
    fn ring_index(&self, seat: usize) -> Option<usize> {
        self.rings_table
            .slot(tenta_pool_runtime::RecordKind::Ring, seat)
            .and_then(|slot| usize::try_from(slot).ok())
    }

    /// **`seat`'s ring**, the free cut ring a take reaches first when it holds none; where no cut ring is free, an idle
    /// seat's by the shared reclaim policy (`PoolRecords::reclaim_ring_beside_unbacked`, ruling 1: not in this pass
    /// (`busy`), not pinned, a seat with no promise first, then one no pass followed in the last
    /// [`tenta_pool_runtime::RING_RECLAIM_PASSES`]), whose drafter context is forgotten. `None`, with nothing moved, when no ring can be had.
    fn take_ring(&mut self, seat: usize, busy: &[usize]) -> Option<usize> {
        let ring = tenta_pool_runtime::RecordKind::Ring;
        if self.rings_table.slot(ring, seat).is_none()
            && self
                .rings_table
                .spares(tenta_pool_runtime::RecordTable::Rings)
                == 0
        {
            let victim = self.rings_table.reclaim_ring_beside_unbacked(seat, busy)?;
            self.held[victim] = None;
            self.prefetched[victim] = None;
            self.drafting[victim] = false;
            return self.ring_index(seat);
        }
        match self.rings_table.take(ring, seat) {
            tenta_pool_runtime::TakeOutcome::Taken { slot, .. } => usize::try_from(slot).ok(),
            _ => None,
        }
    }

    /// Gives `seat`'s ring back to the end of the free rings, if it holds one.
    fn give_ring(&mut self, seat: usize) {
        let _ = self
            .rings_table
            .give(tenta_pool_runtime::RecordKind::Ring, seat);
    }

    /// **Whether `seat` would cut a ring as a record** (ADR-0069 A2-5, the records the promised seats still want): the
    /// seat holding no ring, none free, and the pool not cut to its cap yet.
    pub(crate) fn ring_wanted(&self, seat: usize) -> bool {
        self.ring_index(seat).is_none()
            && self
                .rings_table
                .spares(tenta_pool_runtime::RecordTable::Rings)
                == 0
            && self.rings_cut < self.ring_cap
    }

    /// The rings the pool has cut.
    pub(crate) fn rings_cut(&self) -> usize {
        self.rings_cut
    }

    /// The bytes the device allocated for the pool's rings (tests).
    #[cfg(test)]
    pub(crate) fn ring_allocated_bytes(&self) -> u64 {
        self.keys
            .iter()
            .chain(&self.values)
            .map(MetalBuffer::allocated_bytes)
            .sum::<usize>() as u64
    }

    /// What the last context follow read and held (the captured rows first) and what the last draft pass held, a
    /// buffer each as the device allocated it (a kept buffer may be wider than the pass's list), then the stash and
    /// the slide stage (tests).
    #[cfg(test)]
    pub(crate) fn made_figures(&self) -> (Vec<u64>, Vec<u64>, u64, u64) {
        let allocated = |buffer: &Option<MetalBuffer>| {
            buffer.as_ref().map_or(0, MetalBuffer::allocated_bytes) as u64
        };
        (
            self.made[0].clone(),
            self.made[1].clone(),
            allocated(&self.stash),
            allocated(&self.stage),
        )
    }

    /// The rings of the pool (tests).
    #[cfg(test)]
    pub(crate) fn rings(&self) -> usize {
        self.rings_cut
    }

    /// The ring `seat` holds (tests).
    #[cfg(test)]
    pub(crate) fn ring_of(&self, seat: usize) -> Option<usize> {
        self.ring_index(seat)
    }
}

/// **A drafter's rings as a table of the shared record pools**: `cap` Ring slots over `seats` ids, the first `cut` of them
/// holding memory, charged `charge` together (the device cuts every ring of a layer in one buffer, so a ring is never
/// unmapped alone: the engine's give-back order names no ring).
pub(crate) fn ring_table(
    seats: usize,
    cap: usize,
    cut: usize,
    charge: u64,
) -> tenta_pool_runtime::PoolRecords {
    let mut table = tenta_pool_runtime::PoolRecords::new(
        seats,
        tenta_pool_runtime::RecordCaps::counted(0, 0, 0, cap),
        tenta_pool_runtime::RecordRule::default(),
    );
    note_rings_cut(&mut table, 0..cut, charge / cut.max(1) as u64);
    table
}

/// **The rings `cut` hold memory now**, each charged `each`: noted on the shared table, so a take reaches them first.
pub(crate) fn note_rings_cut(
    table: &mut tenta_pool_runtime::PoolRecords,
    cut: std::ops::Range<usize>,
    each: u64,
) {
    for ring in cut {
        let Ok(slot) = u32::try_from(ring) else {
            continue;
        };
        table.set_backing(
            tenta_pool_runtime::RecordSlot {
                table: tenta_pool_runtime::RecordTable::Rings,
                slot,
            },
            Some(tenta_pool_runtime::SlotBacking {
                parts: vec![tenta_pool_runtime::RecordPart {
                    place: tenta_pool_runtime::RecordPlace::Card(0),
                    bytes: each,
                }],
                backed: each,
                reserve: each,
            }),
        );
    }
}

/// **A pass of at most this many rows leaves its captured rows in its drafter's stash** and the
/// drafter's context follow planned (TF-P02-104, 2026-11-13; the DSpine drafter's
/// `crate::hybrid::dspine` pass and the DFlash drafter's): a decode step of the seats, a short
/// verify. A wider pass (a prompt chunk) follows at once, after the planned ones.
pub(crate) const DRAFTER_STASH_PASS_ROWS: usize = 64;
pub(crate) use crate::dspine::DFLASH_STASH_ROWS;

/// **A DFlash context follow planned and not yet run**: per stash row its seat (`usize::MAX`
/// none), logical position, the ring base it was placed under and its rotary position; each seat's
/// end; the slides `(seat, shift, kept, base made, first kept row copied)` first (a slide copies no row below the ring's
/// window at its prompt's end, which no follow need have written).
#[derive(Default)]
pub(crate) struct DflashPending {
    pub(crate) rows: usize,
    seats: Vec<usize>,
    logical: Vec<usize>,
    base_at: Vec<usize>,
    positions: Vec<u32>,
    /// **Rows no drafter reads** (`tenta_pool_runtime::draft_contexts::unread_rows`, ABI 48): below the ring's window at
    /// their prompt's end, so a follow may skip their projection and append.
    unread: Vec<bool>,
    pub(crate) end: Vec<Option<usize>>,
    slides: Vec<(usize, usize, usize, usize, usize)>,
}

impl DflashPending {
    /// Nothing planned, for `seats` seats.
    pub(crate) fn for_seats(seats: usize) -> Self {
        Self {
            end: vec![None; seats],
            ..Self::default()
        }
    }

    /// Grows the planned rows to `rows`, the new ones writing nothing.
    fn reach(&mut self, rows: usize) {
        if self.seats.len() < rows {
            self.seats.resize(rows, usize::MAX);
            self.logical.resize(rows, 0);
            self.base_at.resize(rows, 0);
            self.positions.resize(rows, 0);
            self.unread.resize(rows, false);
        }
        self.rows = self.rows.max(rows);
    }
}

impl DflashState {
    /// The record of what the target chose after each row of `seat`'s last pass.
    pub(crate) fn selected_mut(&mut self, seat: usize) -> Option<&mut Vec<(usize, u32)>> {
        self.selected.get_mut(seat)
    }
}

/// Tests (diagnostic): **the drafter's work a pass does**, cut so its parts can be timed apart: all of it, the taps
/// captured with no follow run, or nothing captured.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DflashCost {
    Whole,
    CaptureOnly,
    Nothing,
}

/// Draft passes a seat may go without asking before it is no longer fed ahead.
const QUIET_ROUNDS: usize = 16;

/// **The leading rows of a follow of `total` rows it skips**, `lead` of them read by no draft (ABI 48): all of them
/// where every row is unread and no slide rides the follow; otherwise whole tiles of 64 rows, keeping at least the rows
/// that take the matrix tile ([`crate::kernels::MPP_MIN_TOKENS`]) where the follow took it, so every row left runs the
/// product it ran unskipped (a follow shorter than that skips nothing).
pub(crate) const fn follow_skip(lead: usize, total: usize, slides: bool) -> usize {
    const TILE: usize = 64;
    let floor = crate::kernels::MPP_MIN_TOKENS as usize;
    if lead >= total && !slides {
        return total;
    }
    if total < floor {
        return 0;
    }
    let most = if lead < total - floor {
        lead
    } else {
        total - floor
    };
    most / TILE * TILE
}

/// One run the context follows: the seat, the position its rows start at, how many rows, and the
/// first row of the pass's captured rows.
#[derive(Clone)]
pub(crate) struct DflashRun {
    pub(crate) seat: usize,
    pub(crate) first: usize,
    pub(crate) count: usize,
    pub(crate) row: usize,
}

/// Ring placements for a wide target pass. A pass that skips its taps must slide the ring at
/// the same rows as one that captures them. The whole pass can be wider than the ring itself.
fn follow_windows(chunk: u64, rows: usize) -> impl Iterator<Item = (usize, usize)> {
    let width = crate::placement::pass_rows(chunk) as usize;
    (0..rows)
        .step_by(width)
        .map(move |from| (from, from.saturating_add(width).min(rows)))
}

/// **Where a write lands in a seat's ring**: the physical row of its first position, the window's
/// base, and the slide the write needs first, `(rows to shift by, rows kept)`.
pub(crate) struct RingPlacement {
    physical: usize,
    base: usize,
    slide: Option<(usize, usize)>,
}

/// One seat asked to draft: where it stands and the committed token not yet fed.
#[derive(Clone, Copy)]
pub(crate) struct DflashRequest {
    pub(crate) seat: usize,
    pub(crate) anchor: u32,
}

/// **The vocabulary and hidden widths of the target a drafter rides on.**
#[derive(Clone, Copy)]
pub(crate) struct DrafterWidths {
    pub(crate) hidden: usize,
    pub(crate) vocabulary: usize,
}

/// **What the drafter needs of the engine it rides on** (the hybrid engine, the dense engine): its
/// one drafter slot, its kernels, its seats and positions, and the three products the drafter asks
/// of the target: a Q8 product over the drafter's own weights, the target's embedding gather and the
/// target's head. Everything else in this file is the drafter's own and the same for both.
pub(crate) trait DrafterHost {
    fn dflash_slot(&self) -> &Option<Box<DflashState>>;
    fn dflash_slot_mut(&mut self) -> &mut Option<Box<DflashState>>;
    fn drafter_kernels(&self) -> &KernelSet;
    fn drafter_widths(&self) -> DrafterWidths;
    /// How many layers the target has: a drafter names its capture layers among them.
    fn drafter_target_layers(&self) -> usize;
    /// The prompt pass's rows the target's scratch is cut for: the drafter's widest follow.
    fn drafter_pass_chunk(&self) -> u64;
    /// **Keeps the capture role of the target's scratch at `buffer`**, made for the rows a drafter's follow reads at the
    /// widest pass: a pass then captures into the kept buffer, and the follow gives it back
    /// ([`Self::drafter_keep_capture`]).
    fn drafter_capture_at(&mut self, buffer: MetalBuffer);
    /// Whether the target's short passes plan their follows in the drafter's stash (the hybrid engine's; a dense target's
    /// follows run at once).
    fn drafter_stashes(&self) -> bool;
    /// **Whether every follow is committed behind its pass, not waited for** (2026-12-17; the dense engine's): a follow
    /// left on the device holds its capture until it is settled ([`DflashDrive::dflash_settle`]), and a second capture
    /// made at the attach takes its place in the target's scratch meanwhile. Elsewhere only a pipelined prompt's follows
    /// go behind ([`DflashDrive::dflash_follow_behind`]).
    fn drafter_follows_behind(&self) -> bool {
        false
    }
    /// Gives a capture the follow has read back to the target's scratch.
    fn drafter_keep_capture(&mut self, buffer: MetalBuffer);
    /// **The rows the target's widest pass captures** (the capture kept from the attach): the prompt pass's, and on the
    /// Metal Stream program its wide word where one is offered (its follow walks that pass in windows of the prompt
    /// pass's rows).
    fn drafter_capture_rows(&self) -> usize {
        crate::placement::pass_rows(self.drafter_pass_chunk()) as usize
    }
    /// **Keeps the second capture**, of [`Self::drafter_capture_rows`] and made at the attach: the segments of a prompt
    /// pass cut by its layers (ABI 80) write their taps into it.
    fn drafter_keep_cut_capture(&mut self, buffer: MetalBuffer);
    fn drafter_seats(&self) -> usize;
    fn drafter_held(&self, seat: usize) -> usize;
    fn drafter_verify_pending(&self, seat: usize) -> bool;
    /// The position the drafter's rotary uses for the target's position `index` of `seat`.
    fn drafter_rotary_position(&self, seat: usize, index: usize) -> usize;
    /// **The bytes the pool's budget charges `buffers` ring buffers of `bytes` each** (`OneBudget(P)`,
    /// each in whole pages; 0 without a budget).
    fn drafter_ring_charge(&self, buffers: usize, bytes: usize) -> u64;
    /// **Makes room under the pool's budget for rings of `charge` bytes**, before they are allocated;
    /// refused when they do not fit. Nothing to do without a budget.
    fn drafter_room_for_rings(&mut self, device: &MetalDevice, charge: u64) -> AppleResult<()>;
    /// **Charges the drafter's allocated rings** to the pool's budget.
    fn drafter_hold_rings(&mut self, charge: u64) -> AppleResult<()>;
    /// The engine's seat pool, whose budget a ring map the device refused shrinks (plan 3.5).
    fn drafter_pool_mut(&mut self) -> &mut crate::seats::SeatPool;
    fn drafter_set_rows_mode(&mut self, on: bool);
    /// Why a drafter cannot attach now (the pass captures another list of layers), or `None`.
    fn drafter_blocked(&self) -> Option<&'static str>;
    /// A `Q8_0` interleaved product over the drafter's own weights.
    #[allow(clippy::too_many_arguments)]
    fn drafter_product_view<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        weights: MetalView<'s>,
        format: BlockFormat,
        shape: (u32, u32, u32),
        tokens: u32,
        input: usize,
        output: usize,
        half: usize,
        convert: bool,
    ) -> AppleResult<()>;
    /// The target's head over `rows` rows of `input` into `output`: the vocabulary's `words` (`(first, count)`, `None`
    /// every one), `convert` where the product makes the rows' half copy.
    #[allow(clippy::too_many_arguments)]
    fn drafter_head<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        arena: &ArenaView<'s>,
        rows: u32,
        words: Option<(u32, u32)>,
        input: usize,
        output: usize,
        half: usize,
        convert: bool,
    ) -> AppleResult<()>;
    /// The target's embedding gather for `rows` rows and the table it reads.
    fn drafter_embedding<'a>(
        &self,
        arena: &ArenaView<'a>,
        rows: usize,
    ) -> AppleResult<(GatherShape, MetalView<'a>)>;
}

/// **The drafter's context and draft passes**, the same on every engine that hosts one.
pub(crate) trait DflashDrive: DrafterHost {
    /// **`seat`'s drafter context holds no position at or past `position`** (a pipelined prompt whose pass failed, its
    /// seat set back to the passes before it; the review of 9869e6691, its Medium): the planned follows run and every
    /// follow on the device settled, a context reaching past `position` is cut back to it where its ring still holds
    /// `position` (the rows below it are the completed passes' follows, the rows past it rewritten by the prompt resumed),
    /// and forgotten where it does not.
    fn dflash_hold_at_most(&mut self, device: &MetalDevice, seat: usize, position: usize) {
        self.dflash_flush(device);
        self.dflash_settle();
        let Some(state) = self.dflash_slot_mut().as_mut() else {
            return;
        };
        let Some(held) = state.held_at(seat) else {
            return;
        };
        if held <= position {
            return;
        }
        let base = state.base.get(seat).copied().unwrap_or(usize::MAX);
        if base <= position {
            state.held[seat] = Some(position);
        } else {
            state.forget(seat);
        }
    }

    /// **Tests: `seat`'s drafter context as its ring holds it** (the planned follows run first and every follow on the
    /// device settled): each layer's key rows, then each layer's value rows, from the ring's base up to what the seat
    /// holds; `None` for a seat no ring holds.
    #[cfg(test)]
    fn dflash_context_of(&mut self, device: &MetalDevice, seat: usize) -> Option<Vec<u8>> {
        self.dflash_flush(device);
        self.dflash_settle();
        let state = self.dflash_slot().as_ref()?;
        let ring = state.ring_index(seat)?;
        let held = state.held.get(seat).copied().flatten()?;
        let base = *state.base.get(seat)?;
        let row = state.weights.shape.kv_width() * 2;
        let (at, length) = (ring * state.ring * row, (held - base) * row);
        let mut bytes = Vec::with_capacity(2 * state.keys.len() * length);
        for buffer in state.keys.iter().chain(&state.values) {
            bytes.extend_from_slice(buffer.as_bytes().get(at..at + length)?);
        }
        Some(bytes)
    }

    /// **Where the prompt of `seat`'s prefill call ends** (ABI 48, `prompt_end`, none unknown): the rows a follow of that
    /// call plans below the ring's window there are skipped ([`DflashPending`]'s `unread`, fixed when the rows are
    /// planned). The note is the call's alone: the executor notes it before the call and clears it (`None`) once the call
    /// answers, refused or not, and a reset seat drops it, so a step that names no prompt end (a decode, another entry's
    /// prompt) never reads an earlier request's.
    fn dflash_note_prompt_end(&mut self, seat: usize, prompt_end: Option<usize>) {
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            if state.prompt_ends.len() <= seat {
                state.prompt_ends.resize(seat + 1, None);
            }
            state.prompt_ends[seat] = prompt_end;
        }
    }

    /// **Waits for a follow committed behind a pipelined prompt's pass** ([`DflashState`]'s `follow_flight`): one that
    /// failed leaves the contexts of the seats it wrote unknown (`follow_seats`; the drafter only ever costs speed).
    fn dflash_settle(&mut self) {
        let Some(flight) = self
            .dflash_slot_mut()
            .as_mut()
            .and_then(|state| state.follow_flight.take())
        else {
            return;
        };
        let failed = flight.finish().is_err();
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            // the capture it read is the spare now
            if let Some(capture) = state.follow_capture.take() {
                state.capture_spare = Some(capture);
            }
            let seats = std::mem::take(&mut state.follow_seats);
            if failed {
                for seat in seats {
                    state.forget(seat);
                }
            }
        }
    }

    /// **A pipelined prompt's follows go behind its passes** (`on`) or no longer (off): `seat`'s ring is made first, while
    /// no pass is on the device, since a follow behind the passes makes none.
    ///
    /// Neither end waits for a follow (2026-12-17). At the start the follows planned in the stash are committed ahead
    /// of the first pass, so the first follow behind a pass settles them with that pass already on the device; a follow
    /// flushed behind the first pass would be settled by the next follow, holding the host on that pass while the one
    /// after it is not yet encoded. At the end the last follow stays on the device: whatever next touches what it reads
    /// settles it first (`take_rings`, the draft, a ring given back), so the first token never waits for it (Gemma 4
    /// 12B's 1K prompt paid 2.8 ms for the stash's follow and 1.8 ms for the last one).
    fn dflash_follow_behind(&mut self, device: &MetalDevice, seat: usize, on: bool) {
        if self.dflash_slot().is_none() {
            return;
        }
        if on {
            self.dflash_make_rings_for(device, &[seat]);
            self.dflash_flush(device);
        }
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            state.behind = on;
        }
    }

    /// **A pass is to run `tokens` at the end of `seat`'s text**: the count of its last tokens inside the vocabulary's part
    /// moves with them. The rows a verify gives back were counted too, which only sends a seat back to the whole head for a
    /// while; the picks a chained round makes on the device are not, which only costs a draft the words it could not name.
    fn dflash_note_text(&mut self, seat: usize, tokens: &[u32]) {
        let vocabulary = self.drafter_widths().vocabulary;
        if let Some(state) = self.dflash_slot_mut().as_mut()
            && let Some(part) = crate::dspine::dflash_part(&state.weights.shape, vocabulary)
            && let Some(inside) = state.inside.get_mut(seat)
        {
            *inside = part.inside_after(*inside, tokens);
        }
    }

    /// **A pass carried `runs`** (`(seat, first, count, row)`): each seat's feed note moves
    /// (`tenta_pool_runtime::draft_contexts::after_pass`: an ask clears its idle passes, a one-row run counts one), and a
    /// seat that went [`tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES`] decode passes without asking a draft is
    /// let go: the host's gate held it plain, so its context is forgotten and its ring given back. Its follows still planned
    /// are never run (the follow writes no row of a seat that holds nothing, and runs nothing where no row is written), and
    /// a pass none of whose seats feeds captures no tap ([`Self::dflash_pass_feeds`]); either engine's passes keep it. A seat that is still fed keeps
    /// every row: its follows run before its next draft (`dflash_draft`'s flush), bit for bit the follows a seat that asked
    /// every step ran. A DSpine drafter keeps its own rule.
    fn dflash_note_pass(&mut self, runs: &[(usize, usize, usize, usize)]) {
        let seats = self.drafter_seats();
        let Some(state) = self.dflash_slot_mut().as_mut() else {
            return;
        };
        if state.feed.len() != seats {
            state.feed = vec![(false, false, 0); seats];
        }
        let mut lets_go = Vec::new();
        for &(seat, first, count, _) in runs {
            // a run from zero is the seat's next request: the gate's let-go ends with the request it named
            if first == 0
                && let Some(gone) = state.let_go.get_mut(seat)
            {
                *gone = false;
            }
            let Some(note) = state.feed.get_mut(seat) else {
                continue;
            };
            // **a run from zero starts the seat's context again, its idle passes with it** (the review of 9869e6691, its
            // second High): an in-place restart of a seat let go is fed again, so its next chunk captures
            if first == 0 {
                *note = (false, false, 0);
            }
            *note = tenta_pool_runtime::draft_contexts::after_pass(*note, count, false);
            if note.2 >= tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES
                && state.held_at(seat).is_some()
            {
                lets_go.push(seat);
            }
        }
        if lets_go.is_empty() {
            return;
        }
        // **a ring given back may be one a follow on the device reads**: settled only then (2026-12-17). A wait at every
        // pass held the host on a follow queued behind the pass before, so the next pass went on the device only once
        // the host had encoded it after that wait, a bubble of a pass's encoding a pass of a pipelined prompt (Gemma 4
        // 12B's 1K prompt 1.9 % slower with its drafter attached)
        self.dflash_settle();
        let Some(state) = self.dflash_slot_mut().as_mut() else {
            return;
        };
        for seat in lets_go {
            state.forget(seat);
            state.give_ring(seat);
            if let Some(drafting) = state.drafting.get_mut(seat) {
                *drafting = false;
            }
            if let Some(slot) = state.prefetched.get_mut(seat) {
                *slot = None;
            }
        }
    }

    /// **The host's gate let `seat`'s request go** (ABI 86's `let_go_drafting`, the shared
    /// `tenta_pool_runtime::draft_contexts::note_let_go`): its feed note stands idle, so no pass feeds it from this call on
    /// (a pass none of whose seats feeds captures no tap, and a chained round plans no follow of it), no draft is made
    /// ahead for it, and the next pass that carries it lets its context go and gives its ring back
    /// ([`Self::dflash_note_pass`]), where the idle rule waited out its count of fed passes. **The seat is drafted no more**
    /// (the review of AMD's adoption, its High): its proposals made ahead are dropped, an ask for it answers no proposal and
    /// notes no ask ([`Self::dflash_draft_one`]), no other seat's pass drafts ahead for it and no pass of several requests
    /// drafts it ([`Self::dflash_draft`]), until its next request starts (a run from position zero, a reset). Nothing is
    /// settled here, so no follow or chained round in flight is waited for. A DSpine drafter keeps its own rule.
    fn dflash_let_go(&mut self, seat: usize) {
        let seats = self.drafter_seats();
        // a seat past the pool's is no seat: nothing grows for it (the review of `8bdb5ba7b`)
        if seat >= seats {
            return;
        }
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            tenta_pool_runtime::draft_contexts::note_let_go(&mut state.feed, seats, seat);
            if state.let_go.len() <= seat {
                state.let_go.resize(seat + 1, false);
            }
            state.let_go[seat] = true;
            if let Some(drafting) = state.drafting.get_mut(seat) {
                *drafting = false;
            }
            if let Some(slot) = state.prefetched.get_mut(seat) {
                *slot = None;
            }
        }
    }

    /// **Whether the host's gate let `seat` go** and its next request has not started ([`Self::dflash_let_go`]).
    fn dflash_let_go_of(&self, seat: usize) -> bool {
        self.dflash_slot()
            .as_ref()
            .is_some_and(|state| state.let_go.get(seat).copied().unwrap_or(false))
    }

    /// **Whether the idle rule let `seat`'s context go** ([`Self::dflash_note_pass`]): it holds none, and its decode passes
    /// without a draft reached the rule's count. A seat whose context was lost any other way answers no.
    fn dflash_went_idle(&self, seat: usize) -> bool {
        self.dflash_slot().as_ref().is_some_and(|state| {
            state.held_at(seat).is_none()
                && !tenta_pool_runtime::draft_contexts::feeds_drafter(&state.feed, seat, Some(0))
        })
    }

    /// **Whether a pass of `runs` (`(seat, first)`) feeds the attached DFlash drafter**: one of its seats does
    /// ([`DflashState::feeds`]); a pass none of whose seats does captures no tap. Any other drafter, or none, answers yes.
    fn dflash_pass_feeds(&self, mut runs: impl Iterator<Item = (usize, usize)>) -> bool {
        self.dflash_slot()
            .as_ref()
            .is_none_or(|state| runs.any(|(seat, first)| state.feeds(seat, first)))
    }

    /// **Attaches the drafter from its image's bytes**: every seat must hold nothing, and the
    /// shape must be this target's.
    fn attach_dflash_image(
        &mut self,
        device: &MetalDevice,
        image: DflashImage<'_>,
        declared: &DFlashShape,
        projections: DFlashEncoding,
    ) -> AppleResult<()> {
        self.attach_dflash_from(
            device,
            image,
            (declared, projections),
            (DFLASH_RING, DFLASH_KEPT),
            DFLASH_POOL_RINGS,
        )
    }

    /// [`Self::attach_dflash_image`] with the ring a seat holds cut to `ring` positions, a slide
    /// keeping `kept` of them.
    #[cfg(test)]
    fn attach_dflash_ring(
        &mut self,
        device: &MetalDevice,
        image: &[u8],
        declared: &DFlashShape,
        ring: usize,
        kept: usize,
    ) -> AppleResult<()> {
        self.attach_dflash_from(
            device,
            DflashImage::Bytes(image),
            (declared, DFlashEncoding::Q8_0),
            (ring, kept),
            DFLASH_POOL_RINGS,
        )
    }

    /// [`Self::attach_dflash_ring`] with a pool of `rings` rings.
    #[cfg(test)]
    fn attach_dflash_pool(
        &mut self,
        device: &MetalDevice,
        image: &[u8],
        declared: &DFlashShape,
        (ring, kept): (usize, usize),
        rings: usize,
    ) -> AppleResult<()> {
        self.attach_dflash_from(
            device,
            DflashImage::Bytes(image),
            (declared, DFlashEncoding::Q8_0),
            (ring, kept),
            rings,
        )
    }

    fn attach_dflash_from(
        &mut self,
        device: &MetalDevice,
        image: DflashImage<'_>,
        (declared, projections): (&DFlashShape, DFlashEncoding),
        (ring, kept): (usize, usize),
        rings: usize,
    ) -> AppleResult<()> {
        // The pass captures one list of layers: the dump's, while it records.
        if let Some(reason) = self.drafter_blocked() {
            return Err(AppleRefusal::NotComputed(reason.to_owned()));
        }
        // a causal window must lie inside what a slide keeps; a layer with no mask reads what the ring holds (the
        // window behind the block: lossless, it costs acceptance only past the kept positions)
        let widest = declared
            .windows
            .iter()
            .flatten()
            .copied()
            .max()
            .unwrap_or(0);
        if kept + declared.block_size + 1 > ring
            || kept <= declared.radius.min(ring / 2)
            || kept <= widest
        {
            return Err(malformed(
                "the DFlash ring cannot keep the attention's reach".to_owned(),
            ));
        }
        if (0..self.drafter_seats()).any(|seat| self.drafter_held(seat) != 0) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        if declared
            .target_layers
            .iter()
            .any(|layer| *layer as usize >= self.drafter_target_layers())
        {
            return Err(malformed(
                "the DFlash drafter names a layer this target does not have".to_owned(),
            ));
        }
        let weights = DflashWeights::from_image(
            device,
            &self.drafter_widths(),
            image,
            declared,
            projections,
        )?;
        let seats = self.drafter_seats();
        let row = declared.kv_width() * 2;
        // The pool's rings, never more than the seats (`dflash_pool_rings`, the host's charge).
        let ring_cap = rings.min(dflash_pool_rings(seats));
        // under a budget one ring is cut, the others when a seat needs one (records, S4b)
        let rings = if self.drafter_ring_charge(1, 1) > 0 {
            1
        } else {
            ring_cap
        };
        let charge = self.drafter_ring_charge(2 * declared.layers, rings * ring * row);
        self.drafter_room_for_rings(device, charge)?;
        // a map past what the device can give is refused before it is made (plan 3.5)
        let free = || crate::seats::device_can_give(device);
        self.drafter_pool_mut().guard(charge, free)?;
        let held = self.drafter_pool_mut().holding();
        let made: AppleResult<(Vec<MetalBuffer>, Vec<MetalBuffer>)> = (0..declared.layers)
            .map(|_| {
                Ok((
                    device.allocate_as(held, rings * ring * row)?,
                    device.allocate_as(held, rings * ring * row)?,
                ))
            })
            .collect::<AppleResult<Vec<_>>>()
            .map(|pairs| pairs.into_iter().unzip());
        // a ring map the device refused shrinks the budget (plan 3.5)
        let (keys, values) = self.drafter_pool_mut().backed(charge, free, made)?;
        let stage = device.allocate((kept * row).max(4))?;
        // the follow's and the draft pass's own buffers at their widest and the capture at the widest pass, made here as
        // the charge prices them (`crate::dspine::dflash_working_bytes`), so no pass allocates them and the device holds
        // the drafter's charge from the attach
        let pass = crate::placement::pass_rows(self.drafter_pass_chunk()) as usize;
        let made = |list: Vec<usize>| {
            list.into_iter()
                .map(|bytes| device.allocate(bytes.max(4)).map(Some))
                .collect::<Result<Vec<_>, _>>()
        };
        let pass_buffers = [
            made(crate::dspine::dflash_follow_buffer_bytes(
                declared,
                pass.max(crate::dspine::DFLASH_STASH_ROWS),
            ))?,
            made(crate::dspine::dflash_draft_buffer_bytes(
                declared,
                declared.vocabulary as usize,
                ring_cap,
                declared.block_size.saturating_sub(1),
            ))?,
        ];
        let capture_bytes =
            crate::dspine::dflash_capture_bytes(declared, self.drafter_capture_rows().max(pass));
        let capture = device.allocate(capture_bytes.max(4))?;
        let cut_capture = device.allocate(capture_bytes.max(4))?;
        // the second capture of a target whose follows go behind its passes (priced with the drafter,
        // `crate::dspine::dflash_fixed_past_image_bytes`)
        let capture_spare = if self.drafter_follows_behind() {
            Some(device.allocate(capture_bytes.max(4))?)
        } else {
            None
        };
        // the planned follows' stash where the target plans them, priced with the drafter
        let stash = if self.drafter_stashes() {
            Some(device.allocate(
                (declared.target_layers.len() * DFLASH_STASH_ROWS * declared.model_dim * 4).max(4),
            )?)
        } else {
            None
        };
        // charged once every buffer is made, so a refused one leaves no charge and no kept capture behind
        self.drafter_hold_rings(charge)?;
        self.drafter_capture_at(capture);
        self.drafter_keep_cut_capture(cut_capture);
        *self.dflash_slot_mut() = Some(Box::new(DflashState {
            weights,
            keys,
            values,
            ring,
            kept,
            rings_table: ring_table(seats, ring_cap, rings, charge),
            rings_cut: rings,
            ring_cap,
            stage: Some(stage),
            held: vec![Some(0); seats],
            base: vec![0; seats],
            selected: vec![Vec::new(); seats],
            prefetched: vec![None; seats],
            drawn: DrawnDrafts::default(),
            drafting: vec![false; seats],
            quiet: vec![0; seats],
            pending: DflashPending::for_seats(seats),
            feed: vec![(false, false, 0); seats],
            let_go: vec![false; seats],
            inside: vec![0; seats],
            stash,
            stash_off: false,
            follow_flight: None,
            prompt_ends: Vec::new(),
            follow_seats: Vec::new(),
            follow_capture: None,
            capture_spare,
            behind: false,
            #[cfg(test)]
            cost: DflashCost::Whole,
            pass_buffers,
            #[cfg(test)]
            made: Default::default(),
            #[cfg(test)]
            skipped: 0,
        }));
        Ok(())
    }

    /// The target layers whose residual this engine's passes capture, in drafter order.
    fn dflash_capture_layers(&self) -> Vec<usize> {
        self.dflash_slot()
            .as_ref()
            .filter(|state| state.captures())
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

    /// **Cuts the rings `seats` need beside the free ones** (`OneBudget(P)`, the memory plan's S4b),
    /// up to the pool's most: each layer's keys and values re-cut one ring larger a ring, the rings
    /// already cut copied in place (a ring's rows stay at their offsets, so no bit moves), the growth
    /// charged to the pool's budget as a record. A growth the budget or the device cannot hold cuts
    /// nothing, and the seats it was for are not followed. Nothing to do where every ring is cut.
    fn dflash_make_rings_for(&mut self, device: &MetalDevice, seats: &[usize]) {
        // (a pipelined prompt's follows make no ring: passes reading the target's cache are on the device)
        if self
            .dflash_slot()
            .as_ref()
            .is_some_and(|state| state.behind)
        {
            return;
        }
        self.dflash_settle();
        let Some(state) = self.dflash_slot().as_ref() else {
            return;
        };
        let mut wanted: Vec<usize> = seats
            .iter()
            .copied()
            .filter(|seat| state.ring_index(*seat).is_none())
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
            .min(state.ring_cap.saturating_sub(state.rings_cut));
        if grow == 0 {
            return;
        }
        let (layers, ring_bytes, before) = (
            state.keys.len(),
            state.ring * state.weights.shape.kv_width() * 2,
            state.rings_cut,
        );
        let after = before + grow;
        let old_charge = self.drafter_ring_charge(2 * layers, before * ring_bytes);
        let new_charge = self.drafter_ring_charge(2 * layers, after * ring_bytes);
        if self
            .drafter_room_for_rings(device, new_charge.saturating_sub(old_charge))
            .is_err()
        {
            return;
        }
        // **a growth past what the device can give is refused before it is made** (plan 3.5): the new
        // rings are cut while the old ones live, so their whole charge is the peak
        let grown = new_charge.saturating_sub(old_charge);
        let free = || crate::seats::device_can_give(device);
        if let Some(can_give) = self.drafter_pool_mut().past_device(new_charge, free) {
            let _ = self.drafter_pool_mut().refuse_map(grown, can_give);
            return;
        }
        let held = self.drafter_pool_mut().holding();
        let Some(state) = self.dflash_slot().as_ref() else {
            return;
        };
        let regrown: AppleResult<Vec<MetalBuffer>> = state
            .keys
            .iter()
            .chain(&state.values)
            .map(|old| crate::seats::regrown(device, held, old, after * ring_bytes))
            .collect();
        // a ring map the device refused shrinks the budget (plan 3.5)
        let Ok(mut regrown) = self.drafter_pool_mut().backed(grown, free, regrown) else {
            return;
        };
        if self.drafter_hold_rings(new_charge).is_err() {
            return;
        }
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            let values = regrown.split_off(layers);
            state.keys = regrown;
            state.values = values;
            note_rings_cut(
                &mut state.rings_table,
                before..after,
                new_charge.saturating_sub(old_charge) / grow as u64,
            );
            state.rings_cut = after;
        }
    }

    /// Forgets everything the drafter knows of `seat`; it holds nothing again, and its ring goes
    /// back to the pool.
    fn dflash_reset(&mut self, seat: usize) {
        // a follow still on the device writes the seat's ring and, failed, would forget the seat once it is reset or
        // taken by another: it is settled before the ring goes back
        self.dflash_settle();
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            state.give_ring(seat);
            if let Some(note) = state.feed.get_mut(seat) {
                *note = (false, false, 0);
            }
            if let Some(held) = state.held.get_mut(seat) {
                *held = Some(0);
            }
            if let Some(base) = state.base.get_mut(seat) {
                *base = 0;
            }
            if let Some(record) = state.selected.get_mut(seat) {
                record.clear();
            }
            if let Some(inside) = state.inside.get_mut(seat) {
                *inside = 0;
            }
            if let Some(slot) = state.prefetched.get_mut(seat) {
                *slot = None;
            }
            if let Some(drafting) = state.drafting.get_mut(seat) {
                *drafting = false;
            }
            if let Some(end) = state.prompt_ends.get_mut(seat) {
                *end = None;
            }
            if let Some(gone) = state.let_go.get_mut(seat) {
                *gone = false;
            }
        }
    }

    /// **Starts `seat`'s drafter context at `position`**, as if its window had slid past everything
    /// before it: the next pass of the seat must begin there. For a seat attached to a snapshot,
    /// whose positions below `position` were never run through this engine's passes.
    /// The seat takes its ring from the pool here; one the pool cannot give is unknown.
    fn dflash_start_at(&mut self, seat: usize, position: usize) {
        self.dflash_reset(seat);
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            let ringed = state.take_ring(seat, &[seat]).is_some();
            if let Some(held) = state.held.get_mut(seat) {
                *held = ringed.then_some(position);
            }
            if let Some(base) = state.base.get_mut(seat) {
                *base = position;
            }
        }
    }

    /// **Drafts for `seat` after `anchor`, and in the same pass for every other seat that has
    /// been drafting and whose next anchor its last pass already chose**, so a round of
    /// concurrent requests reads the drafter's weights once rather than once a request. A draft
    /// made ahead is answered when its seat asks for the same position and anchor.
    fn dflash_draft_one(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        anchor: u32,
        want: usize,
    ) -> AppleResult<Vec<u32>> {
        // a seat the gate let go is drafted no more and asks nothing (ABI 86)
        if self.dflash_let_go_of(seat) {
            return Ok(Vec::new());
        }
        // a follow that failed forgets its seats: settled before the seat's position or its proposals made ahead are read
        self.dflash_settle();
        let position = self.drafter_held(seat);
        let seats = self.drafter_seats();
        {
            let state = self
                .dflash_slot_mut()
                .as_mut()
                .ok_or(AppleRefusal::OutOfRange)?;
            if let Some(drafting) = state.drafting.get_mut(seat) {
                *drafting = true;
            }
            if let Some(quiet) = state.quiet.get_mut(seat) {
                *quiet = 0;
            }
            // the host asked this seat a draft (the drafts made ahead for the others below are no asks)
            tenta_pool_runtime::draft_contexts::note_asked(&mut state.feed, seats, seat);
            if let Some(slot) = state.prefetched.get_mut(seat)
                && let Some((at, token, tokens)) = slot.take()
                && at == position
                && token == anchor
                && tokens.len() >= want
                && state.drawn.stands(seat, position, anchor)
            {
                return Ok(tokens);
            }
        }
        let mut requests = vec![DflashRequest { seat, anchor }];
        let most = 8_usize;
        for other in 0..seats {
            if requests.len() >= most {
                break;
            }
            if other == seat || !self.dflash_can_draft(other) || self.dflash_let_go_of(other) {
                continue;
            }
            let held = self.drafter_held(other);
            let Some(state) = self.dflash_slot_mut().as_mut() else {
                break;
            };
            if !state.drafting[other] {
                continue;
            }
            state.quiet[other] += 1;
            if state.quiet[other] > QUIET_ROUNDS {
                state.drafting[other] = false;
                continue;
            }
            let predicted = state.selected[other]
                .iter()
                .find(|(at, _)| *at + 1 == held)
                .map(|(_, token)| *token);
            let already = state.prefetched[other]
                .as_ref()
                .is_some_and(|(at, token, _)| {
                    Some(*token) == predicted
                        && *at == held
                        && state.drawn.stands(other, held, *token)
                });
            if let (Some(token), false) = (predicted, already)
                && (token as usize) < self.drafter_widths().vocabulary
            {
                requests.push(DflashRequest {
                    seat: other,
                    anchor: token,
                });
            }
        }
        let proposals = self.dflash_draft(device, arena, &requests, want)?;
        let mut answers = proposals.into_iter();
        let mine = answers.next().unwrap_or_default();
        for (request, tokens) in requests.iter().skip(1).zip(answers) {
            let position = self.drafter_held(request.seat);
            if let Some(state) = self.dflash_slot_mut().as_mut()
                && let Some(slot) = state.prefetched.get_mut(request.seat)
            {
                *slot = Some((position, request.anchor, tokens));
            }
        }
        Ok(mine)
    }

    /// **The draw `seat` drafts under from now on** (ABI 46): its next draft's first proposal under `params`, `None` greedily. A
    /// drafter without a selector proposes its greedy tokens whatever the draw.
    fn dflash_draft_under(
        &mut self,
        seat: usize,
        params: Option<tenta_device::plugin::repr::SamplingParamsRepr>,
    ) {
        let position = self.drafter_held(seat);
        if let Some(state) = self.dflash_slot_mut().as_mut()
            && state.weights.shape.selector.is_some()
        {
            state
                .drawn
                .set(seat, params.map(|params| (position, params)));
        }
    }

    /// **`tokens`, `seat`'s draft after `anchor`, as the records of `draft_sampled`** ([`DrawnDrafts::answer`]); the count
    /// written.
    fn dflash_drawn(
        &self,
        seat: usize,
        anchor: u32,
        tokens: &[u32],
        out: &mut [tenta_device::plugin::repr::DraftProposalRepr],
    ) -> usize {
        let walk = (seat, self.drafter_held(seat), anchor);
        self.dflash_slot()
            .as_ref()
            .map_or(0, |state| state.drawn.answer(walk, tokens, out))
    }

    /// A seat whose verify kept `kept` of the rows it ran from `first`: the context holds
    /// `first + kept`.
    fn dflash_commit(&mut self, seat: usize, first: usize, kept: usize) {
        if let Some(state) = self.dflash_slot_mut().as_mut()
            && let Some(held) = state.held.get_mut(seat)
            && held.is_some_and(|now| now >= first)
        {
            *held = Some(first + kept);
        }
    }

    /// Whether the drafter can draft for `seat` now: its context reaches the seat's last position.
    fn dflash_can_draft(&self, seat: usize) -> bool {
        self.dflash_slot().as_ref().is_some_and(|state| {
            state.ring_index(seat).is_some()
                && state.held.get(seat).copied().flatten() == Some(self.drafter_held(seat))
                && !self.drafter_verify_pending(seat)
        })
    }

    /// The most proposals one draft carries.
    fn dflash_block(&self) -> usize {
        self.dflash_slot()
            .as_ref()
            .map_or(0, |state| state.weights.shape.block_size - 1)
    }

    /// **A pass's own buffer of role `index` of its list** (`pass` 0 the follow, 1 the draft): the kept one where it
    /// holds `bytes`, else one cut for this pass, which is kept after it ([`Self::keep_pass_buffers`]).
    fn pass_buffer(
        &mut self,
        device: &MetalDevice,
        pass: usize,
        index: usize,
        bytes: usize,
    ) -> AppleResult<MetalBuffer> {
        let need = bytes.max(4);
        // a kept buffer too small for this pass goes before its larger one is cut: the role never holds two
        let kept = self
            .dflash_slot_mut()
            .as_mut()
            .and_then(|state| state.pass_buffers[pass].get_mut(index))
            .and_then(Option::take)
            .filter(|buffer| buffer.byte_len() >= need);
        match kept {
            Some(buffer) => Ok(buffer),
            None => Ok(device.allocate(need)?),
        }
    }

    /// [`Self::pass_buffer`] holding `bytes` at its start.
    fn pass_upload(
        &mut self,
        device: &MetalDevice,
        pass: usize,
        index: usize,
        bytes: &[u8],
    ) -> AppleResult<MetalBuffer> {
        let mut buffer = self.pass_buffer(device, pass, index, bytes.len())?;
        buffer.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
        Ok(buffer)
    }

    /// Keeps a pass's own buffers, in its list's order, for the next pass of its kind.
    fn keep_pass_buffers(&mut self, pass: usize, buffers: impl Iterator<Item = MetalBuffer>) {
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            let kept = &mut state.pass_buffers[pass];
            for (index, buffer) in buffers.enumerate() {
                if kept.len() <= index {
                    kept.resize_with(index + 1, || None);
                }
                // the larger of what was kept and what the pass held
                if kept[index]
                    .as_ref()
                    .is_none_or(|held| held.byte_len() < buffer.byte_len())
                {
                    kept[index] = Some(buffer);
                }
            }
        }
    }

    /// The seats' rings, taken out of the state to sit in a command buffer's set: every layer's
    /// keys, then every layer's values, then the slide's stage.
    fn take_rings(&mut self) -> AppleResult<Vec<MetalBuffer>> {
        // a follow still on the device holds them
        self.dflash_settle();
        self.lend_rings()
    }

    /// [`Self::take_rings`] with a follow still on the device: for a set only the device writes, given back
    /// ([`Self::return_rings`]) before the follow is settled.
    fn lend_rings(&mut self) -> AppleResult<Vec<MetalBuffer>> {
        let state = self
            .dflash_slot_mut()
            .as_mut()
            .ok_or(AppleRefusal::OutOfRange)?;
        let mut rings = std::mem::take(&mut state.keys);
        rings.append(&mut state.values);
        rings.push(state.stage.take().ok_or(AppleRefusal::OutOfRange)?);
        Ok(rings)
    }

    /// Gives the rings back, in the order [`Self::take_rings`] made them.
    fn return_rings(&mut self, mut rings: Vec<MetalBuffer>) {
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            let layers = state.weights.shape.layers;
            if rings.len() > 2 * layers {
                if let Some(stage) = rings.drain(2 * layers..).next() {
                    state.stage = Some(stage);
                }
                state.values = rings.split_off(layers);
                state.keys = rings;
            }
        }
    }

    /// **Where a write of logical `first ..end` lands in `seat`'s ring**, sliding the window first
    /// when it would pass the end: the physical row of `first`, the base and the slide.
    fn dflash_place(&mut self, seat: usize, first: usize, end: usize) -> Option<RingPlacement> {
        let state = self.dflash_slot_mut().as_mut()?;
        let base = *state.base.get(seat)?;
        if first < base {
            return None;
        }
        let (ring, keep) = (state.ring, state.kept);
        if end - base <= ring {
            return Some(RingPlacement {
                physical: first - base,
                base,
                slide: None,
            });
        }
        let moved = first.saturating_sub(keep).max(base);
        if end - moved > ring {
            return None;
        }
        state.base[seat] = moved;
        Some(RingPlacement {
            physical: first - moved,
            base: moved,
            slide: Some((moved - base, first - moved)),
        })
    }

    /// **Appends the context's keys and values for the rows a pass captured into a buffer of its
    /// own**, after the planned follows: one command buffer for every run, a pass wider than the prompt pass's rows
    /// (the Stream program's wide word, a cut pass's landed taps) walked in windows of those rows, each one follow of
    /// its rows (the follow's priced buffers and a ring's slide hold one prompt pass's rows, never a wide word's).
    fn dflash_follow(
        &mut self,
        device: &MetalDevice,
        runs: &[DflashRun],
        captured: MetalBuffer,
    ) -> AppleResult<()> {
        self.dflash_flush(device);
        let seats: Vec<usize> = runs.iter().map(|run| run.seat).collect();
        self.dflash_make_rings_for(device, &seats);
        let total = runs
            .iter()
            .map(|run| run.row + run.count)
            .max()
            .unwrap_or(0);
        if total == 0 {
            self.drafter_keep_capture(captured);
            return Ok(());
        }
        let seats = self
            .dflash_slot()
            .as_ref()
            .map_or(0, |state| state.held.len());
        let mut held = Some(captured);
        let mut outcome = Ok(());
        for (from, to) in follow_windows(self.drafter_pass_chunk(), total) {
            if outcome.is_err() {
                break;
            }
            // each run's rows inside the window, at their rows from the window's start
            let part: Vec<DflashRun> = runs
                .iter()
                .filter_map(|run| {
                    let (start, end) = (run.row.max(from), (run.row + run.count).min(to));
                    (start < end).then(|| DflashRun {
                        seat: run.seat,
                        first: run.first + (start - run.row),
                        count: end - start,
                        row: start - from,
                    })
                })
                .collect();
            let mut plan = DflashPending::for_seats(seats);
            plan.reach(to - from);
            match self.dflash_plan(&part, 0, &mut plan) {
                Ok(true) => {
                    let Some(captured) = held.take() else {
                        outcome = Err(AppleRefusal::OutOfRange);
                        break;
                    };
                    let (encoded, back) =
                        self.dflash_follow_encode(device, captured, (total, from), &plan);
                    held = back;
                    outcome = encoded;
                }
                Ok(false) => {}
                Err(refusal) => outcome = Err(refusal),
            }
        }
        // the capture goes back to the target's scratch, kept from pass to pass (the drafter's charge prices it); one a
        // follow left on the device reads stays with the drafter until it is settled, the spare in its place
        if let Some(buffer) = held {
            let in_flight = self.dflash_slot().as_ref().is_some_and(|state| {
                state.follow_flight.is_some() && state.follow_capture.is_none()
            });
            let spare = if in_flight {
                self.dflash_slot_mut().as_mut().map(|state| {
                    state.follow_capture = Some(buffer);
                    state.capture_spare.take()
                })
            } else {
                self.drafter_keep_capture(buffer);
                None
            };
            if let Some(Some(spare)) = spare {
                self.drafter_keep_capture(spare);
            }
        }
        outcome
    }

    /// **Lets the context follow a pass whose rows the stash holds from row `at`** (TF-P02-104,
    /// 2026-11-13, as the DSpine drafter's): the runs are planned now, every row's position, base
    /// and slide fixed as a follow would fix them, and run later with the passes planned beside them
    /// ([`Self::dflash_flush`]). A run that rewrites positions a planned run writes, starts its
    /// context again, or slides a ring a planned run writes runs after them.
    fn dflash_follow_stashed(&mut self, device: &MetalDevice, runs: &[DflashRun], at: usize) {
        self.dflash_follow_stashed_waiting(device, runs, at, true);
    }

    /// [`Self::dflash_follow_stashed`], **running the planned follows only where `may_wait`**: a chained round's follow
    /// is planned behind passes the host has not collected, some of which wait on the device for rows the host stages only
    /// once it collects the round before, so a flush there (which waits for its own command buffer) would wait for itself.
    /// Without `may_wait` a run that would have to flush first leaves its seat's context unknown (it drafts nothing until
    /// it starts again), and the stash is never run; [`Self::dflash_chain_follows_unwaited`] keeps a chained round to
    /// what plans with no flush.
    fn dflash_follow_stashed_waiting(
        &mut self,
        device: &MetalDevice,
        runs: &[DflashRun],
        at: usize,
        may_wait: bool,
    ) {
        // **a chained round's follow takes nothing** (the review of dd18917d1, its High): no ring grows, none is taken
        // or reclaimed from another seat, so no record is made room for and no target cache is cut while commands that
        // read them are in flight. Only a seat that holds its ring and whose context stands where its run begins is
        // planned; any other seat of the round is not followed, its context unknown from here
        let kept: Vec<DflashRun>;
        let runs = if may_wait {
            let seats: Vec<usize> = runs.iter().map(|run| run.seat).collect();
            self.dflash_make_rings_for(device, &seats);
            runs
        } else {
            let Some(state) = self.dflash_slot_mut().as_mut() else {
                return;
            };
            kept = runs
                .iter()
                .filter(|run| {
                    let planned = state.ring_index(run.seat).is_some()
                        && state.held_at(run.seat) == Some(run.first);
                    if !planned && let Some(held) = state.held.get_mut(run.seat) {
                        *held = None;
                    }
                    planned
                })
                .cloned()
                .collect();
            if kept.is_empty() {
                return;
            }
            &kept
        };
        let conflict = self.dflash_slot().as_ref().is_some_and(|state| {
            runs.iter().any(|run| {
                state
                    .pending
                    .end
                    .get(run.seat)
                    .copied()
                    .flatten()
                    .is_some_and(|end| {
                        run.first != end
                            || state.base.get(run.seat).is_some_and(|base| {
                                (run.first + run.count).saturating_sub(*base) > state.ring
                            })
                    })
            })
        });
        if conflict && !may_wait {
            if let Some(state) = self.dflash_slot_mut().as_mut() {
                for run in runs {
                    if let Some(held) = state.held.get_mut(run.seat) {
                        *held = None;
                    }
                }
            }
            return;
        }
        if conflict {
            self.dflash_flush(device);
        }
        let rows = runs
            .iter()
            .map(|run| run.row + run.count)
            .max()
            .unwrap_or(0);
        let mut pending = match self.dflash_slot_mut().as_mut() {
            Some(state) => std::mem::take(&mut state.pending),
            None => return,
        };
        pending.reach(at + rows);
        let planned = self.dflash_plan(runs, at, &mut pending);
        let Some(state) = self.dflash_slot_mut().as_mut() else {
            return;
        };
        state.pending = pending;
        if planned.is_err() {
            for run in runs {
                if let Some(held) = state.held.get_mut(run.seat) {
                    *held = None;
                }
            }
            return;
        }
        if may_wait && state.pending.rows + DRAFTER_STASH_PASS_ROWS > DFLASH_STASH_ROWS {
            self.dflash_flush(device);
        }
    }

    /// **Whether a chained round of steps `(seat, position)` plans its DFlash follows with no wait** (2026-12-15): its taps
    /// go to the stash ([`Self::dflash_stash_at`]: no more than [`DRAFTER_STASH_PASS_ROWS`] rows, the stash there
    /// already), each seat that feeds holds its ring and stands at its step, continuing its planned follows within its ring,
    /// and the stash keeps a short pass's rows free after it: no ring, stash or record is made and no follow runs before
    /// the next pass that may wait for it. Any other drafter, or none, answers yes.
    fn dflash_chain_follows_unwaited(&self, steps: &[(usize, usize)]) -> bool {
        let Some(state) = self.dflash_slot().as_ref() else {
            return true;
        };
        let rows = steps.len();
        !state.stash_off
            && rows <= DRAFTER_STASH_PASS_ROWS
            && state.stash.is_some()
            && state.pending.rows + rows + DRAFTER_STASH_PASS_ROWS <= DFLASH_STASH_ROWS
            && steps.iter().all(|&(seat, position)| {
                // a seat that feeds holds its ring and stands at its step (the review of dd18917d1, its High: planning
                // takes no ring); a seat that does not feed is not followed
                !state.feeds(seat, position)
                    || (state.ring_index(seat).is_some()
                        && state.held_at(seat) == Some(position)
                        && state
                            .pending
                            .end
                            .get(seat)
                            .copied()
                            .flatten()
                            .is_none_or(|end| {
                                end == position
                                    && state.base.get(seat).is_none_or(|base| {
                                        (position + 1).saturating_sub(*base) <= state.ring
                                    })
                            }))
            })
    }

    /// **The stash row a pass of `count` rows captures into**, or `None` when it captures into a
    /// buffer of its own: a pass of at most [`DRAFTER_STASH_PASS_ROWS`] rows while the stash holds
    /// them. The stash is cut at the first such pass, never while rows are planned in it.
    fn dflash_stash_at(&mut self, device: &MetalDevice, count: usize) -> Option<usize> {
        let state = self.dflash_slot_mut().as_mut()?;
        if count == 0
            || count > DRAFTER_STASH_PASS_ROWS
            || state.pending.rows + count > DFLASH_STASH_ROWS
            || state.stash_off
        {
            return None;
        }
        if state.stash.is_none() {
            if state.pending.rows > 0 {
                return None;
            }
            let shape = &state.weights.shape;
            let bytes = shape.target_layers.len() * DFLASH_STASH_ROWS * shape.model_dim * 4;
            state.stash = Some(device.allocate(bytes.max(4)).ok()?);
        }
        Some(state.pending.rows)
    }

    /// Lends the stash to a pass that captures into it.
    fn dflash_take_stash(&mut self) -> Option<MetalBuffer> {
        self.dflash_slot_mut().as_mut()?.stash.take()
    }

    /// Takes the stash back from the pass that captured into it.
    fn dflash_return_stash(&mut self, stash: MetalBuffer) {
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            state.stash = Some(stash);
        }
    }

    /// **Runs the planned follows** in one command buffer over the stash's rows; with the stash gone
    /// every seat a planned run writes is unknown from here.
    fn dflash_flush(&mut self, device: &MetalDevice) {
        let Some(state) = self.dflash_slot_mut().as_mut() else {
            return;
        };
        if state.pending.rows == 0 {
            return;
        }
        #[cfg(test)]
        if state.cost == DflashCost::CaptureOnly {
            let seats = state.pending.end.len();
            state.pending = DflashPending::for_seats(seats);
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
                let (outcome, stash) =
                    self.dflash_follow_encode(device, stash, (DFLASH_STASH_ROWS, 0), &pending);
                if let (Some(stash), Some(state)) = (stash, self.dflash_slot_mut().as_mut()) {
                    state.stash = Some(stash);
                }
                outcome
            }
            None => Err(AppleRefusal::OutOfRange),
        };
        if outcome.is_err()
            && let Some(state) = self.dflash_slot_mut().as_mut()
        {
            for seat in written {
                if let Some(held) = state.held.get_mut(seat) {
                    *held = None;
                }
            }
        }
    }

    /// [`Self::dflash_flush`], the follow left on the device (`follow_flight`; one there already is settled first).
    fn dflash_flush_behind(&mut self, device: &MetalDevice) {
        let Some(behind) = self
            .dflash_slot_mut()
            .as_mut()
            .map(|state| std::mem::replace(&mut state.behind, true))
        else {
            return;
        };
        self.dflash_flush(device);
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            state.behind = behind;
        }
    }

    /// **Notes each seat's promise on the rings' shared table** (the reclaim's first tier is a seat with no promise): from
    /// the pool's grants under its budget; a pool with none says nothing, which leaves every ring to the idle-pass tier.
    fn dflash_note_promises(&mut self) {
        let seats = self.drafter_seats();
        let pool = self.drafter_pool_mut();
        if pool.budget().is_none() {
            return;
        }
        let promised: Vec<usize> = pool.promised_seats().collect();
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            for seat in 0..seats {
                state.rings_table.promise(seat, promised.contains(&seat));
            }
        }
    }

    /// **Plans `runs` into `plan` at its rows from `at`**: a run continues the context, or rewrites
    /// positions it already holds; a run from zero starts it again; anything else leaves the seat's
    /// context unknown. Answers whether any row was placed.
    fn dflash_plan(
        &mut self,
        runs: &[DflashRun],
        at: usize,
        plan: &mut DflashPending,
    ) -> AppleResult<bool> {
        let mut placed_any = false;
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            // a target pass the drafter follows: the clock of the shared reclaim, with the seats' promises noted
            state.rings_table.appended(runs.iter().map(|run| run.seat));
        }
        self.dflash_note_promises();
        for run in runs {
            if run.count == 0 {
                continue;
            }
            let held = self
                .dflash_slot()
                .as_ref()
                .and_then(|state| state.held.get(run.seat).copied())
                .ok_or(AppleRefusal::OutOfRange)?;
            if run.first == 0 {
                if let Some(state) = self.dflash_slot_mut().as_mut() {
                    state.held[run.seat] = Some(0);
                    state.base[run.seat] = 0;
                }
            } else if !held.is_some_and(|now| run.first <= now) {
                if let Some(state) = self.dflash_slot_mut().as_mut() {
                    state.held[run.seat] = None;
                }
                continue;
            }
            // **The seat's ring**, taken from the pool (an idle seat's where it is dry); a seat the
            // pool cannot give one is not followed.
            let ringed = self.dflash_slot_mut().as_mut().is_some_and(|state| {
                let busy: Vec<usize> = runs.iter().map(|run| run.seat).collect();
                state.take_ring(run.seat, &busy).is_some()
            });
            if !ringed {
                if let Some(state) = self.dflash_slot_mut().as_mut() {
                    state.held[run.seat] = None;
                }
                continue;
            }
            let end = run.first + run.count;
            let Some(RingPlacement { base, slide, .. }) =
                self.dflash_place(run.seat, run.first, end)
            else {
                if let Some(state) = self.dflash_slot_mut().as_mut() {
                    state.held[run.seat] = None;
                }
                continue;
            };
            let mut positions = Vec::with_capacity(run.count);
            for offset in 0..run.count {
                positions.push(narrow(
                    self.drafter_rotary_position(run.seat, run.first + offset),
                    "position",
                )?);
            }
            // the positions below the ring's window at the prompt's end (the shared rule): the run's leading rows there,
            // and the kept rows of a slide there, are read by no draft
            let unread_below = |first: usize, count: usize| {
                self.dflash_slot().as_ref().map_or(0, |state| {
                    state
                        .prompt_ends
                        .get(run.seat)
                        .copied()
                        .flatten()
                        .map_or(0, |prompt_end| {
                            tenta_pool_runtime::draft_contexts::unread_rows(
                                first, count, prompt_end, state.ring,
                            )
                        })
                })
            };
            if let Some((shift, kept)) = slide {
                // the kept rows stand at `base..base + kept` once slid
                plan.slides
                    .push((run.seat, shift, kept, base, unread_below(base, kept)));
            }
            let unread = unread_below(run.first, run.count);
            for (offset, position) in positions.into_iter().enumerate() {
                let row = at + run.row + offset;
                plan.seats[row] = run.seat;
                plan.logical[row] = run.first + offset;
                plan.base_at[row] = base;
                plan.positions[row] = position;
                plan.unread[row] = offset < unread;
            }
            if let Some(state) = self.dflash_slot_mut().as_mut() {
                state.held[run.seat] = Some(end);
            }
            if let Some(slot) = plan.end.get_mut(run.seat) {
                *slot = Some(end);
            }
            placed_any = true;
        }
        Ok(placed_any)
    }

    /// **The follow's device work**: the captured rows (`stride` rows a target layer, `plan.rows`
    /// of them read from row `from`) projected into every layer's context keys and values and written to their ring
    /// rows, after the plan's slides. A row is written only while its seat still holds it where the
    /// plan put it (the seat's ring exists, its context reaches past the row and its base is the
    /// plan's); a slide only while its seat's base is the one it made. Answers the outcome and the
    /// captured buffer back.
    #[allow(clippy::too_many_lines)]
    fn dflash_follow_encode(
        &mut self,
        device: &MetalDevice,
        captured: MetalBuffer,
        (stride, from): (usize, usize),
        plan: &DflashPending,
    ) -> (AppleResult<()>, Option<MetalBuffer>) {
        let total = plan.rows;
        let Some(state) = self.dflash_slot().as_ref() else {
            return (Err(AppleRefusal::OutOfRange), Some(captured));
        };
        let window = state.ring;
        let mut targets = vec![u32::MAX; total];
        let mut any = false;
        let mut ringless = Vec::new();
        for (row, target) in targets.iter_mut().enumerate() {
            let seat = plan.seats[row];
            if seat == usize::MAX {
                continue;
            }
            let Some(ring) = state.ring_index(seat) else {
                // No ring holds this seat (it was given to another): its context is unknown.
                if !ringless.contains(&seat) {
                    ringless.push(seat);
                }
                continue;
            };
            let logical = plan.logical[row];
            let holds = state
                .held
                .get(seat)
                .copied()
                .flatten()
                .is_some_and(|held| logical < held)
                && state.base.get(seat) == Some(&plan.base_at[row]);
            if holds
                && let Ok(word) = narrow(ring * window + logical - plan.base_at[row], "ring row")
            {
                *target = word;
                any = true;
            }
        }
        // A slide is of the ring its seat holds now, by that ring's index.
        let slides: Vec<(usize, usize, usize, usize)> = plan
            .slides
            .iter()
            .filter(|(seat, _, _, base, _)| state.base.get(*seat) == Some(base))
            .filter_map(|&(seat, shift, kept, _, from)| {
                Some((state.ring_index(seat)?, shift, kept, from))
            })
            .collect();
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            for seat in ringless {
                if let Some(held) = state.held.get_mut(seat) {
                    *held = None;
                }
            }
        }
        // **the leading rows no draft reads are skipped** (ABI 48, `tenta_pool_runtime::draft_contexts::unread_rows`):
        // their appends land nowhere and the rows after them take the products they took (a whole tile's rows left
        // out, and as many rows as take the matrix tile kept)
        let skip = follow_skip(
            plan.unread
                .iter()
                .take(total)
                .take_while(|unread| **unread)
                .count(),
            total,
            !slides.is_empty(),
        );
        for target in targets.iter_mut().take(skip) {
            *target = u32::MAX;
        }
        #[cfg(test)]
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            state.skipped += skip;
        }
        let any = any && targets.iter().any(|target| *target != u32::MAX);
        if !any && slides.is_empty() {
            return (Ok(()), Some(captured));
        }
        // the seats this follow writes: its rows' and those whose rings it slides
        let mut written: Vec<usize> = plan
            .seats
            .iter()
            .copied()
            .filter(|&seat| seat != usize::MAX)
            .chain(plan.slides.iter().map(|&(seat, ..)| seat))
            .collect();
        written.sort_unstable();
        written.dedup();
        let mut held = Some(captured);
        let outcome = self.dflash_follow_device(
            device,
            &mut held,
            (stride, from + skip),
            total - skip,
            &targets[skip..],
            &plan.positions[skip..],
            &slides,
        );
        // (a follow left on the device is the one just encoded: the encode settled any before it)
        if let Some(state) = self.dflash_slot_mut().as_mut()
            && state.follow_flight.is_some()
        {
            state.follow_seats = written;
        }
        (outcome, held)
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn dflash_follow_device(
        &mut self,
        device: &MetalDevice,
        captured: &mut Option<MetalBuffer>,
        (stride, from): (usize, usize),
        total: usize,
        targets: &[u32],
        positions: &[u32],
        slides: &[(usize, usize, usize, usize)],
    ) -> AppleResult<()> {
        let (shape, layers, window) = {
            let state = self
                .dflash_slot()
                .as_ref()
                .ok_or(AppleRefusal::OutOfRange)?;
            (
                state.weights.shape.clone(),
                state.weights.shape.layers,
                state.ring,
            )
        };
        let d = shape.model_dim;
        let kv = shape.kv_width();
        let rows = narrow(total, "rows")?;
        let hidden_u = narrow(d, "width")?;
        let kv_heads = narrow(shape.kv_heads, "key-value heads")?;
        let head_dim = narrow(shape.head_dim, "head width")?;
        let rotary = RotaryShape::new(rows, kv_heads, head_dim, head_dim, RotaryPairing::Split)?;
        let table = floats(&rotary.table(shape.rope_base, &positions[..total])?);
        let targets: Vec<u8> = targets.iter().flat_map(|word| word.to_le_bytes()).collect();
        let layers_captured = shape.target_layers.len();
        if from + total > stride
            || captured.as_ref().map_or(0, MetalBuffer::byte_len) < layers_captured * stride * d * 4
        {
            return Err(AppleRefusal::OutOfRange);
        }
        // a prompt chunk's follow runs the matrix tile (2026-12-17): the decode kernel reads the drafter's weights once
        // every sixteen rows, which cost Gemma 4 12B's 10K prompt 5 % with its drafter on; a short follow takes the
        // decode kernel by its own row count, and no follow's rows are exact (the target's verify decides every token)
        self.drafter_set_rows_mode(false);
        let mut set = self.take_rings()?;
        let ring_slots = set.len();
        let stage_slot = ring_slots - 1;
        let slot = |role: usize| ring_slots + role;
        const CAPTURED: usize = 0;
        const TABLE: usize = 1;
        const INPUT: usize = 2;
        const ACCUMULATED: usize = 3;
        const SUMMED: usize = 4;
        const PART: usize = 5;
        const NORMED: usize = 6;
        const KEY: usize = 7;
        const VALUE: usize = 8;
        const KEY_NORMED: usize = 9;
        const HALF: usize = 10;
        const TARGETS: usize = 11;
        set.push(captured.take().ok_or(AppleRefusal::OutOfRange)?);
        let built = (|| -> AppleResult<()> {
            // the follow's own buffers are the priced list's (`crate::dspine::dflash_follow_buffer_bytes`), kept
            // from follow to follow
            let list = crate::dspine::dflash_follow_buffer_bytes(&shape, total);
            let last = list.len() - 1;
            set.push(self.pass_upload(device, 0, 0, &table)?);
            for (index, bytes) in list.iter().enumerate().take(last).skip(1) {
                set.push(self.pass_buffer(device, 0, index, *bytes)?);
            }
            set.push(self.pass_upload(device, 0, last, &targets)?);
            Ok(())
        })();
        #[cfg(test)]
        if built.is_ok()
            && let Some(state) = self.dflash_slot_mut().as_mut()
        {
            state.made[0] = set[ring_slots..]
                .iter()
                .map(|buffer| buffer.allocated_bytes() as u64)
                .collect();
        }
        let outcome = built.and_then(|()| {
            let this: &Self = self;
            let state = this
                .dflash_slot()
                .as_ref()
                .ok_or(AppleRefusal::OutOfRange)?;
            let weights = &state.weights;
            let kernels = this.drafter_kernels();
            let norm_rows = RmsNormShape::new(rows, hidden_u, shape.epsilon)?;
            let norm_keys = RmsNormShape::new(rows * kv_heads, head_dim, shape.epsilon)?;
            let residual = ElementwiseShape::new(narrow(d * total, "residual")?)?;
            let copy_words = narrow(d * total, "capture")?;
            let mut batch = device.batch(&mut set)?;
            // (the kept rows from `from`: those before it are below the window at their prompt's end)
            for &(ring_index, shift, kept, from) in slides {
                let row_bytes = kv * 2;
                let bytes = kept.saturating_sub(from) * row_bytes;
                if bytes == 0 || !bytes.is_multiple_of(4) {
                    continue;
                }
                let seat_at = (ring_index * window + from) * row_bytes;
                let source_at = seat_at + shift * row_bytes;
                let words = narrow(bytes / 4, "slide")?;
                for ring in (0..layers).flat_map(|layer| [layer, layers + layer]) {
                    batch.encode(move |set| {
                        let ([source], [stage]) = set.slots([ring], [stage_slot])?;
                        kernels.copy_f32(
                            words,
                            MetalView::new(source, source_at, bytes)?,
                            MetalViewMut::new(stage, 0, bytes)?,
                        )
                    })?;
                    batch.encode(move |set| {
                        let ([stage], [target]) = set.slots([stage_slot], [ring])?;
                        kernels.copy_f32(
                            words,
                            MetalView::new(stage, 0, bytes)?,
                            MetalViewMut::new(target, seat_at, bytes)?,
                        )
                    })?;
                }
            }
            for index in 0..layers_captured {
                batch.encode(move |set| {
                    let ([source], [out]) = set.slots([slot(CAPTURED)], [slot(INPUT)])?;
                    let view =
                        MetalView::new(source, (index * stride + from) * d * 4, total * d * 4)?;
                    kernels.copy_f32(copy_words, view, out)
                })?;
                let context = weights.matrix(DFlashMatrix::Context, index)?;
                let target = if index == 0 { ACCUMULATED } else { PART };
                this.drafter_product_view(
                    &mut batch,
                    context.view,
                    context.format,
                    (context.rows, context.columns, context.shift),
                    rows,
                    slot(INPUT),
                    slot(target),
                    slot(HALF),
                    true,
                )?;
                if index > 0 {
                    batch.encode(move |set| {
                        let ([left, right], [out]) =
                            set.slots([slot(ACCUMULATED), slot(PART)], [slot(SUMMED)])?;
                        kernels.residual_add_f32(residual, left, right, out)
                    })?;
                    batch.encode(move |set| {
                        let ([from], [to]) = set.slots([slot(SUMMED)], [slot(ACCUMULATED)])?;
                        kernels.copy_f32(copy_words, from, to)
                    })?;
                }
            }
            let context_norm = weights.vector(DFlashVector::ContextNorm, 0)?;
            batch.encode(move |set| {
                let ([input], [out]) = set.slots([slot(ACCUMULATED)], [slot(NORMED)])?;
                kernels.rms_norm_f32(norm_rows, input, context_norm, out)
            })?;
            for layer in 0..layers {
                let key_norm = weights.vector(DFlashVector::KeyNorm, layer)?;
                for (index, (kind, output)) in [
                    (DFlashMatrix::ContextKey, KEY),
                    (DFlashMatrix::ContextValue, VALUE),
                ]
                .into_iter()
                .enumerate()
                {
                    let plane = weights.matrix(kind, layer)?;
                    this.drafter_product_view(
                        &mut batch,
                        plane.view,
                        plane.format,
                        (plane.rows, plane.columns, plane.shift),
                        rows,
                        slot(NORMED),
                        slot(output),
                        slot(HALF),
                        index == 0,
                    )?;
                }
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([slot(KEY)], [slot(KEY_NORMED)])?;
                    kernels.rms_norm_f32(norm_keys, input, key_norm, out)
                })?;
                batch.encode(move |set| {
                    let ([table], [values]) = set.slots([slot(TABLE)], [slot(KEY_NORMED)])?;
                    kernels.rotary_f32(rotary, values, table)
                })?;
                let append = (rows, narrow(kv, "key-value width")?);
                batch.encode(move |set| {
                    let ([keys, values, targets], [key_rings, value_rings]) = set.slots(
                        [slot(KEY_NORMED), slot(VALUE), slot(TARGETS)],
                        [layer, layers + layer],
                    )?;
                    kernels.dspine_append_f16(
                        append,
                        (keys, values),
                        targets,
                        (key_rings, value_rings),
                    )
                })?;
            }
            if state.behind || this.drafter_follows_behind() {
                // SAFETY: every buffer of the set goes back to the state (rings, the follow's own) or to the caller (the
                // capture, which the scratch keeps through a pipelined prompt), the weights are the state's, and none is
                // written by the host, taken, grown or dropped before `dflash_settle` waits for it (`follow_flight`'s doc)
                #[allow(unsafe_code)]
                let flight = unsafe { batch.detach() };
                return Ok(Some(flight));
            }
            batch.finish()?;
            Ok(None)
        });
        let outcome = outcome.map(|flight| {
            if let Some(state) = self.dflash_slot_mut().as_mut() {
                state.follow_flight = flight;
            }
        });
        // Back to their seats, appended to or not; the follow's own buffers kept; the captured buffer back to the
        // caller.
        let own = set.split_off((ring_slots + 1).min(set.len()));
        self.keep_pass_buffers(0, own.into_iter());
        *captured = set.pop();
        self.return_rings(set);
        outcome
    }

    /// **One draft pass over every request**: each seat's block of the drafter's rows, the
    /// target's head over the first `want` proposal rows of each, greedy. The proposals are
    /// answered per request, in request order. The seats do not change.
    fn dflash_draft(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        requests: &[DflashRequest],
        want: usize,
    ) -> AppleResult<Vec<Vec<u32>>> {
        // a seat the gate let go is drafted in no pass (ABI 86): its requests answer no proposal, the others are drafted alone
        if requests
            .iter()
            .any(|request| self.dflash_let_go_of(request.seat))
        {
            let kept: Vec<DflashRequest> = requests
                .iter()
                .copied()
                .filter(|request| !self.dflash_let_go_of(request.seat))
                .collect();
            let mut drafted = self.dflash_draft(device, arena, &kept, want)?.into_iter();
            return Ok(requests
                .iter()
                .map(|request| {
                    if self.dflash_let_go_of(request.seat) {
                        Vec::new()
                    } else {
                        drafted.next().unwrap_or_default()
                    }
                })
                .collect());
        }
        // A draft reads the rings: the planned follows run first, on the device ahead of the draft's own command buffer (the
        // rings' hazard tracking orders the two), and the draft is waited for alone. A follow that failed forgets its seats
        // behind the draft, whose proposals go with it
        self.dflash_flush_behind(device);
        let (shape, layers, window) = {
            let state = self
                .dflash_slot()
                .as_ref()
                .ok_or(AppleRefusal::OutOfRange)?;
            (
                state.weights.shape.clone(),
                state.weights.shape.layers,
                state.ring,
            )
        };
        let block = shape.block_size;
        let want = want.clamp(1, block - 1);
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        for request in requests {
            if !self.dflash_can_draft(request.seat)
                || request.anchor as usize >= self.drafter_widths().vocabulary
            {
                return Err(AppleRefusal::NotComputed(
                    "the DFlash drafter does not know this seat's history".to_owned(),
                ));
            }
        }
        // each seat's walk is made under its own draw, and what it was drawn from is kept beside it
        let walks: Vec<(usize, usize, u32)> = requests
            .iter()
            .map(|request| {
                (
                    request.seat,
                    self.drafter_held(request.seat),
                    request.anchor,
                )
            })
            .collect();
        let draws: Vec<_> = walks
            .iter()
            .map(|&(seat, position, _)| {
                let state = self.dflash_slot().as_ref()?;
                state.drawn.at(seat, position)
            })
            .collect();
        let mut records = Vec::new();
        let widths = self.drafter_widths();
        let d = shape.model_dim;
        let kv = shape.kv_width();
        let qw = shape.query_width();
        let rows_total = requests.len() * block;
        let compact_rows = requests.len() * want;
        // Where each request's block lands.
        let mut physicals: Vec<usize> = Vec::with_capacity(requests.len());
        let mut bases: Vec<usize> = Vec::with_capacity(requests.len());
        let mut slides: Vec<(usize, usize, usize)> = Vec::new();
        // Each request's ring: every seat that may draft holds one (`dflash_can_draft`).
        let rings: Vec<usize> = requests
            .iter()
            .map(|request| {
                self.dflash_slot()
                    .as_ref()
                    .and_then(|state| state.ring_index(request.seat))
                    .ok_or(AppleRefusal::OutOfRange)
            })
            .collect::<AppleResult<_>>()?;
        for (request, &ring) in requests.iter().zip(&rings) {
            let position = self.drafter_held(request.seat);
            match self.dflash_place(request.seat, position, position + block) {
                Some(RingPlacement {
                    physical,
                    base,
                    slide,
                }) => {
                    if let Some((shift, kept)) = slide {
                        slides.push((ring, shift, kept));
                    }
                    physicals.push(physical);
                    bases.push(base);
                }
                None => {
                    if let Some(state) = self.dflash_slot_mut().as_mut() {
                        state.held[request.seat] = None;
                    }
                    return Err(AppleRefusal::NotComputed(
                        "the DFlash window cannot hold the block".to_owned(),
                    ));
                }
            }
        }
        let rows = narrow(rows_total, "rows")?;
        let hidden_u = narrow(d, "width")?;
        let heads = narrow(shape.heads, "query heads")?;
        let kv_heads = narrow(shape.kv_heads, "key-value heads")?;
        let head_dim = narrow(shape.head_dim, "head width")?;
        let query_rotary = RotaryShape::new(rows, heads, head_dim, head_dim, RotaryPairing::Split)?;
        let key_rotary =
            RotaryShape::new(rows, kv_heads, head_dim, head_dim, RotaryPairing::Split)?;
        let mut positions: Vec<u32> = Vec::with_capacity(rows_total);
        for request in requests {
            let position = self.drafter_held(request.seat);
            for offset in 0..block {
                positions.push(narrow(
                    self.drafter_rotary_position(request.seat, position + offset),
                    "position",
                )?);
            }
        }
        let table = floats(&query_rotary.table(shape.rope_base, &positions)?);
        let mut ids: Vec<u8> = Vec::with_capacity(rows_total * 4);
        for request in requests {
            ids.extend_from_slice(&request.anchor.to_le_bytes());
            for _ in 1..block {
                ids.extend_from_slice(&shape.mask_token.to_le_bytes());
            }
        }
        let (gather, embedding) = self.drafter_embedding(arena, rows_total)?;
        self.drafter_set_rows_mode(true);
        let mut set = self.lend_rings()?;
        let ring_slots = set.len();
        let stage_slot = ring_slots - 1;
        let slot = |role: usize| ring_slots + role;
        const IDS: usize = 0;
        const TABLE: usize = 1;
        const HIDDEN: usize = 2;
        const SPARE: usize = 3;
        const NORMED: usize = 4;
        const COEF: usize = 5;
        const CONV: usize = 6;
        const QUERY: usize = 7;
        const QUERY_NORMED: usize = 8;
        const KEY: usize = 9;
        const KEY_NORMED: usize = 10;
        const VALUE: usize = 11;
        const ATTENDED: usize = 12;
        const PROJECTED: usize = 13;
        const GATE: usize = 14;
        const UP: usize = 15;
        const ACTIVATED: usize = 16;
        const HALF: usize = 17;
        const COMPACT: usize = 18;
        const LOGITS: usize = 19;
        // (LOGITS, LOGITS + 1 and LOGITS + 2: a range of the head's words each)
        const TOKENS: usize = 22;
        const SELECTED: usize = 23;
        // The rows the picks read: every compact row of the head's logits, in order.
        const PICKED_ROWS: usize = 24;
        // The words a draft never proposes (profile 4), where the shape names any.
        const NEVER_PROPOSED: usize = 25;
        // **The words of the head this pass reads**: a seat whose text lies in the vocabulary's part proposes from it alone,
        // whatever the seats beside it read
        let part = crate::dspine::dflash_part(&shape, widths.vocabulary);
        let narrow_seats: Vec<bool> = requests
            .iter()
            .map(|request| {
                part.is_some_and(|part| {
                    self.dflash_slot().as_ref().is_some_and(|state| {
                        let inside = state.inside.get(request.seat).copied().unwrap_or(0);
                        part.serves(inside, request.anchor)
                    })
                })
            })
            .collect();
        let ranges = tenta_pool_runtime::draft_vocabulary::head_ranges(
            narrow(widths.vocabulary, "vocabulary")?,
            part,
            narrow_seats.iter().any(|narrow| !narrow),
        );
        let built = (|| -> AppleResult<()> {
            // the pass's own buffers are the priced list's (`crate::dspine::dflash_draft_buffer_bytes`)
            let list = crate::dspine::dflash_draft_buffer_bytes(
                &shape,
                widths.vocabulary,
                requests.len(),
                want,
            );
            let last = PICKED_ROWS;
            debug_assert_eq!(list.len(), NEVER_PROPOSED + 1);
            set.push(self.pass_upload(device, 1, 0, &ids)?);
            set.push(self.pass_upload(device, 1, 1, &table)?);
            for (index, bytes) in list.iter().enumerate().take(last).skip(2) {
                set.push(self.pass_buffer(device, 1, index, *bytes)?);
            }
            let rows = (0..narrow(compact_rows, "proposal rows")?)
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            set.push(self.pass_upload(device, 1, last, &rows)?);
            // the list's buffer is held whether or not the shape names a word, as it is priced
            let words: Vec<u8> = shape
                .never_proposed
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            set.push(if words.is_empty() {
                self.pass_buffer(device, 1, NEVER_PROPOSED, list[NEVER_PROPOSED])?
            } else {
                self.pass_upload(device, 1, NEVER_PROPOSED, &words)?
            });
            Ok(())
        })();
        #[cfg(test)]
        if built.is_ok()
            && let Some(state) = self.dflash_slot_mut().as_mut()
        {
            state.made[1] = set[ring_slots..]
                .iter()
                .map(|buffer| buffer.allocated_bytes() as u64)
                .collect();
        }
        let outcome = built.and_then(|()| {
            let this: &Self = self;
            let state = this
                .dflash_slot()
                .as_ref()
                .ok_or(AppleRefusal::OutOfRange)?;
            let weights = &state.weights;
            let kernels = this.drafter_kernels();
            let epsilon = shape.epsilon;
            let norm_rows = RmsNormShape::new(rows, hidden_u, epsilon)?;
            let norm_query = RmsNormShape::new(rows * heads, head_dim, epsilon)?;
            let norm_key = RmsNormShape::new(rows * kv_heads, head_dim, epsilon)?;
            let residual = ElementwiseShape::new(narrow(d * rows_total, "residual")?)?;
            let activation = ElementwiseShape::new(narrow(shape.hidden_dim * rows_total, "mlp")?)?;
            let pick = PickShape::new(
                narrow(compact_rows, "proposal rows")?,
                narrow(widths.vocabulary, "vocabulary")?,
                // the whole record: its count of words above negative infinity ends a draft at a row with no candidate
                PickRecord::Whole,
            )?;
            let convolutions = shape.has_convolutions();
            let groups = narrow(d / shape.conv_group.max(1), "convolution groups")?;
            let group_shift = shape.conv_group.trailing_zeros();
            let stride = narrow(shape.conv_rows(), "convolution stride")?;
            let conv_shape = (rows, hidden_u, stride);
            let block_u = narrow(block, "block")?;
            // each layer's reach behind and ahead of its query: an earlier drafter's radius either way, a causal sliding
            // layer its window behind and nothing ahead, a layer with no mask everything the ring holds
            let radius = narrow(shape.radius, "radius")?;
            let reaches: Vec<(u32, u32)> = (0..layers)
                .map(|layer| match shape.windows.get(layer) {
                    None => Ok((radius, radius)),
                    Some(Some(window)) => Ok((narrow(*window, "window")?, 0)),
                    Some(None) => Ok((u32::MAX, u32::MAX)),
                })
                .collect::<AppleResult<_>>()?;
            let mut batch = device.batch(&mut set)?;
            for &(ring_index, shift, kept) in &slides {
                let row_bytes = kv * 2;
                let bytes = kept * row_bytes;
                if bytes == 0 || !bytes.is_multiple_of(4) {
                    continue;
                }
                let seat_at = ring_index * window * row_bytes;
                let source_at = seat_at + shift * row_bytes;
                let words = narrow(bytes / 4, "slide")?;
                for ring in (0..layers).flat_map(|layer| [layer, layers + layer]) {
                    batch.encode(move |set| {
                        let ([source], [stage]) = set.slots([ring], [stage_slot])?;
                        kernels.copy_f32(
                            words,
                            MetalView::new(source, source_at, bytes)?,
                            MetalViewMut::new(stage, 0, bytes)?,
                        )
                    })?;
                    batch.encode(move |set| {
                        let ([stage], [target]) = set.slots([stage_slot], [ring])?;
                        kernels.copy_f32(
                            words,
                            MetalView::new(stage, 0, bytes)?,
                            MetalViewMut::new(target, seat_at, bytes)?,
                        )
                    })?;
                }
            }
            batch.encode(move |set| {
                let ([tokens], [out]) = set.slots([slot(IDS)], [slot(HIDDEN)])?;
                kernels.gather_rows_f32(gather, embedding, tokens, out)
            })?;
            let (mut hidden, mut spare) = (slot(HIDDEN), slot(SPARE));
            for (layer, &reach) in reaches.iter().enumerate().take(layers) {
                let pre_mixer = weights.vector(DFlashVector::PreMixerNorm, layer)?;
                let pre_mlp = weights.vector(DFlashVector::PreMlpNorm, layer)?;
                // A plain drafter (no convolutions) feeds each product the norm's rows and adds the
                // product's rows to the residual.
                let (mixer_in, mixer_out, mlp_in, mlp_out) = if convolutions {
                    (CONV, CONV, CONV, CONV)
                } else {
                    (NORMED, PROJECTED, NORMED, PROJECTED)
                };
                let query_norm = weights.vector(DFlashVector::QueryNorm, layer)?;
                let key_norm = weights.vector(DFlashVector::KeyNorm, layer)?;
                // The mixer: norm, convolution, attention, convolution, residual.
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([hidden], [slot(NORMED)])?;
                    kernels.rms_norm_f32(norm_rows, input, pre_mixer, out)
                })?;
                if convolutions {
                    let conv_pre = weights.vector(DFlashVector::MixerPreConv, layer)?;
                    let coefficients = weights.matrix(DFlashMatrix::MixerConv, layer)?;
                    this.drafter_product_view(
                        &mut batch,
                        coefficients.view,
                        coefficients.format,
                        (coefficients.rows, coefficients.columns, coefficients.shift),
                        rows,
                        slot(NORMED),
                        slot(COEF),
                        slot(HALF),
                        true,
                    )?;
                    batch.encode(move |set| {
                        let ([input, coefficients], [out]) =
                            set.slots([slot(NORMED), slot(COEF)], [slot(CONV)])?;
                        kernels.dflash_conv_f32(
                            conv_shape,
                            (groups, group_shift, 0, block_u),
                            input,
                            conv_pre,
                            coefficients,
                            out,
                        )
                    })?;
                }
                for (index, (kind, output)) in [
                    (DFlashMatrix::Query, QUERY),
                    (DFlashMatrix::Key, KEY),
                    (DFlashMatrix::Value, VALUE),
                ]
                .into_iter()
                .enumerate()
                {
                    let plane = weights.matrix(kind, layer)?;
                    this.drafter_product_view(
                        &mut batch,
                        plane.view,
                        plane.format,
                        (plane.rows, plane.columns, plane.shift),
                        rows,
                        slot(mixer_in),
                        slot(output),
                        slot(HALF),
                        index == 0,
                    )?;
                }
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([slot(QUERY)], [slot(QUERY_NORMED)])?;
                    kernels.rms_norm_f32(norm_query, input, query_norm, out)
                })?;
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([slot(KEY)], [slot(KEY_NORMED)])?;
                    kernels.rms_norm_f32(norm_key, input, key_norm, out)
                })?;
                for (values, rotary) in [(QUERY_NORMED, query_rotary), (KEY_NORMED, key_rotary)] {
                    batch.encode(move |set| {
                        let ([table], [values]) = set.slots([slot(TABLE)], [slot(values)])?;
                        kernels.rotary_f32(rotary, values, table)
                    })?;
                }
                for (index, ring_index) in rings.iter().enumerate() {
                    let seat_at = ring_index * window * kv * 2;
                    let counts = (
                        block_u,
                        narrow(kv, "key-value width")?,
                        narrow(physicals[index], "physical row")?,
                    );
                    let (at, length) = (index * block * kv * 4, block * kv * 4);
                    for (source, ring) in [(slot(KEY_NORMED), layer), (slot(VALUE), layers + layer)]
                    {
                        batch.encode(move |set| {
                            let ([source], [ring]) = set.slots([source], [ring])?;
                            kernels.dflash_append_f16(
                                counts,
                                MetalView::new(source, at, length)?,
                                MetalViewMut::new(ring, seat_at, window * kv * 2)?,
                            )
                        })?;
                    }
                }
                for (index, (request, ring_index)) in requests.iter().zip(&rings).enumerate() {
                    let seat_at = ring_index * window * kv * 2;
                    let first = narrow(this.drafter_held(request.seat), "position")?;
                    let base = narrow(bases[index], "window base")?;
                    let (at, length) = (index * block * qw * 4, block * qw * 4);
                    batch.encode(move |set| {
                        let ([query, keys, values], [out]) = set.slots(
                            [slot(QUERY_NORMED), layer, layers + layer],
                            [slot(ATTENDED)],
                        )?;
                        kernels.dflash_attention_f16(
                            (heads, kv_heads, head_dim),
                            (first, block_u, base),
                            reach,
                            MetalView::new(query, at, length)?,
                            MetalView::new(keys, seat_at, window * kv * 2)?,
                            MetalView::new(values, seat_at, window * kv * 2)?,
                            MetalViewMut::new(out, at, length)?,
                        )
                    })?;
                }
                let output = weights.matrix(DFlashMatrix::Output, layer)?;
                this.drafter_product_view(
                    &mut batch,
                    output.view,
                    output.format,
                    (output.rows, output.columns, output.shift),
                    rows,
                    slot(ATTENDED),
                    slot(PROJECTED),
                    slot(HALF),
                    true,
                )?;
                if convolutions {
                    let conv_post = weights.vector(DFlashVector::MixerPostConv, layer)?;
                    batch.encode(move |set| {
                        let ([input, coefficients], [out]) =
                            set.slots([slot(PROJECTED), slot(COEF)], [slot(CONV)])?;
                        kernels.dflash_conv_f32(
                            conv_shape,
                            (groups, group_shift, 2 * groups, block_u),
                            input,
                            conv_post,
                            coefficients,
                            out,
                        )
                    })?;
                }
                batch.encode(move |set| {
                    let ([left, right], [out]) = set.slots([hidden, slot(mixer_out)], [spare])?;
                    kernels.residual_add_f32(residual, left, right, out)
                })?;
                std::mem::swap(&mut hidden, &mut spare);
                // The MLP: norm, convolution, gated product, convolution, residual.
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([hidden], [slot(NORMED)])?;
                    kernels.rms_norm_f32(norm_rows, input, pre_mlp, out)
                })?;
                if convolutions {
                    let conv_pre = weights.vector(DFlashVector::MlpPreConv, layer)?;
                    let coefficients = weights.matrix(DFlashMatrix::MlpConv, layer)?;
                    this.drafter_product_view(
                        &mut batch,
                        coefficients.view,
                        coefficients.format,
                        (coefficients.rows, coefficients.columns, coefficients.shift),
                        rows,
                        slot(NORMED),
                        slot(COEF),
                        slot(HALF),
                        true,
                    )?;
                    batch.encode(move |set| {
                        let ([input, coefficients], [out]) =
                            set.slots([slot(NORMED), slot(COEF)], [slot(CONV)])?;
                        kernels.dflash_conv_f32(
                            conv_shape,
                            (groups, group_shift, 0, block_u),
                            input,
                            conv_pre,
                            coefficients,
                            out,
                        )
                    })?;
                }
                for (index, (kind, output)) in [(DFlashMatrix::Gate, GATE), (DFlashMatrix::Up, UP)]
                    .into_iter()
                    .enumerate()
                {
                    let plane = weights.matrix(kind, layer)?;
                    this.drafter_product_view(
                        &mut batch,
                        plane.view,
                        plane.format,
                        (plane.rows, plane.columns, plane.shift),
                        rows,
                        slot(mlp_in),
                        slot(output),
                        slot(HALF),
                        index == 0,
                    )?;
                }
                batch.encode(move |set| {
                    let ([gate, up], [out]) =
                        set.slots([slot(GATE), slot(UP)], [slot(ACTIVATED)])?;
                    kernels.gated_silu_f32(activation, gate, up, out)
                })?;
                let down = weights.matrix(DFlashMatrix::Down, layer)?;
                this.drafter_product_view(
                    &mut batch,
                    down.view,
                    down.format,
                    (down.rows, down.columns, down.shift),
                    rows,
                    slot(ACTIVATED),
                    slot(PROJECTED),
                    slot(HALF),
                    true,
                )?;
                if convolutions {
                    let conv_post = weights.vector(DFlashVector::MlpPostConv, layer)?;
                    batch.encode(move |set| {
                        let ([input, coefficients], [out]) =
                            set.slots([slot(PROJECTED), slot(COEF)], [slot(CONV)])?;
                        kernels.dflash_conv_f32(
                            conv_shape,
                            (groups, group_shift, 2 * groups, block_u),
                            input,
                            conv_post,
                            coefficients,
                            out,
                        )
                    })?;
                }
                batch.encode(move |set| {
                    let ([left, right], [out]) = set.slots([hidden, slot(mlp_out)], [spare])?;
                    kernels.residual_add_f32(residual, left, right, out)
                })?;
                std::mem::swap(&mut hidden, &mut spare);
            }
            let output_norm = weights.vector(DFlashVector::OutputNorm, 0)?;
            batch.encode(move |set| {
                let ([input], [out]) = set.slots([hidden], [slot(NORMED)])?;
                kernels.rms_norm_f32(norm_rows, input, output_norm, out)
            })?;
            // The proposal rows of every block, together.
            for index in 0..requests.len() {
                let (from, to) = ((index * block + 1) * d * 4, index * want * d * 4);
                let words = narrow(want * d, "proposal rows")?;
                batch.encode(move |set| {
                    let ([source], [target]) = set.slots([slot(NORMED)], [slot(COMPACT)])?;
                    kernels.copy_f32(
                        words,
                        MetalView::new(source, from, want * d * 4)?,
                        MetalViewMut::new(target, to, want * d * 4)?,
                    )
                })?;
            }
            for (index, (words, _)) in ranges.iter().enumerate() {
                this.drafter_head(
                    &mut batch,
                    arena,
                    narrow(compact_rows, "proposal rows")?,
                    part.map(|_| *words),
                    slot(COMPACT),
                    slot(LOGITS) + index,
                    slot(HALF),
                    index == 0,
                )?;
            }
            if shape.selector.is_some() {
                // The selector's hidden projection shares the head's half copy of the rows.
                let projection = weights.matrix(DFlashMatrix::SelectorProjection, 0)?;
                this.drafter_product_view(
                    &mut batch,
                    projection.view,
                    projection.format,
                    (projection.rows, projection.columns, projection.shift),
                    narrow(compact_rows, "proposal rows")?,
                    slot(COMPACT),
                    slot(SELECTED),
                    slot(HALF),
                    false,
                )?;
            }
            // The words a draft never proposes out of every row before any pick (ADR-0016 amendment of 2026-12-16):
            // a proposal is only ever checked by the target, so the mask moves no answer, only what a draft offers.
            if !shape.never_proposed.is_empty() {
                let mask = (
                    narrow(compact_rows, "proposal rows")?,
                    narrow(widths.vocabulary, "vocabulary")?,
                    narrow(shape.never_proposed.len(), "never-proposed words")?,
                );
                batch.encode(move |set| {
                    let ([list], [logits]) = set.slots([slot(NEVER_PROPOSED)], [slot(LOGITS)])?;
                    kernels.picks.dflash_mask_words_f32(mask, list, logits)
                })?;
            }
            // Each proposal is its row's greedy pick (`GreedyPickRepr::of_row`); a row of nothing
            // but NaN names no token, and a row with no word above negative infinity (every word NaN, masked or
            // `-inf`) none worth proposing: its draft ends there.
            if shape.selector.is_none() {
                batch.encode(move |set| {
                    let ([logits, indices], [out]) =
                        set.slots([slot(LOGITS), slot(PICKED_ROWS)], [slot(TOKENS)])?;
                    kernels.picks.pick_rows_f32(pick, logits, indices, out)
                })?;
            }
            // (where each range's candidates stand among the answers)
            let mut answers: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
            if shape.selector.is_some() {
                let mut at = 0;
                for (index, ((_, count), _)) in ranges.iter().enumerate() {
                    let bytes = crate::dspine::top_candidate_bytes(compact_rows, *count as usize);
                    let rows_of = (narrow(compact_rows, "proposal rows")?, *count);
                    batch.encode_beside(index > 0, move |set| {
                        let ([logits], [out]) =
                            set.slots([slot(LOGITS) + index], [slot(TOKENS)])?;
                        kernels.picks.top_candidates_f32(
                            rows_of,
                            logits,
                            MetalViewMut::new(out, at, bytes)?,
                        )
                    })?;
                    answers.push((at, bytes / compact_rows));
                    at += bytes;
                }
            }
            batch.finish()?;
            if let Some(selector) = shape.selector {
                // a selector drafter's proposals are its walk's: without the codebooks it has none
                let (predecessor, successor) =
                    weights.codebooks().ok_or(AppleRefusal::OutOfRange)?;
                let hidden = f32s(set[slot(SELECTED)].as_bytes(), compact_rows * selector.rank);
                let answered = set[slot(TOKENS)].as_bytes();
                let mut indices = Vec::with_capacity(compact_rows * SELECTOR_TOP_K);
                let mut values = Vec::with_capacity(compact_rows * SELECTOR_TOP_K);
                for row in 0..compact_rows {
                    let own = ranges
                        .iter()
                        .zip(&answers)
                        .filter(|((_, in_part), _)| *in_part || !narrow_seats[row / want])
                        .filter_map(|(((first, _), _), (at, bytes))| {
                            Some((*first, answered.get(at + row * bytes..)?.get(..*bytes)?))
                        });
                    for (word, value) in crate::kernels::merged_candidates(own) {
                        indices.push(word);
                        values.push(value);
                    }
                }
                let anchors: Vec<u32> = requests.iter().map(|request| request.anchor).collect();
                let (paths, drawn) = walk_paths_drawn(
                    &anchors,
                    &draws,
                    want,
                    selector.rank,
                    (&indices, &values),
                    &hidden,
                    (predecessor, successor),
                );
                records = drawn;
                return Ok(paths);
            }
            Ok(proposals_of(
                set[slot(TOKENS)].as_bytes(),
                want,
                requests.len(),
            ))
        });
        let own = set.split_off(ring_slots.min(set.len()));
        self.keep_pass_buffers(1, own.into_iter());
        self.return_rings(set);
        // (complete with the draft behind it: the one queue runs them in order)
        self.dflash_settle();
        let outcome = outcome.map(|mut drafts| {
            for (request, draft) in requests.iter().zip(&mut drafts) {
                if !self.dflash_can_draft(request.seat) {
                    draft.clear();
                }
            }
            drafts
        });
        if let Some(state) = self.dflash_slot_mut().as_mut() {
            if outcome.is_err() {
                for request in requests {
                    state.held[request.seat] = None;
                }
            } else {
                let mut records = records.into_iter();
                for walk in walks {
                    state.drawn.walked(walk, records.next().flatten());
                }
            }
        }
        outcome
    }

    /// **Lets the attached DFlash drafter's context follow a pass that just ran**, from the rows it
    /// captured; a context that cannot (the pass was out of order, or a command failed) is
    /// forgotten and the target is none the worse.
    fn follow_dflash_runs(
        &mut self,
        device: &MetalDevice,
        runs: &[(usize, usize, usize, usize)],
        captured: MetalBuffer,
    ) {
        if self.dflash_slot().is_none() {
            return;
        }
        let follow: Vec<DflashRun> = runs
            .iter()
            .map(|&(seat, first, count, row)| DflashRun {
                seat,
                first,
                count,
                row,
            })
            .collect();
        if self.dflash_follow(device, &follow, captured).is_err()
            && let Some(state) = self.dflash_slot_mut().as_mut()
        {
            for run in runs {
                if let Some(held) = state.held.get_mut(run.0) {
                    *held = None;
                }
            }
        }
    }
}

impl DflashDrive for HybridEngine {}

impl DrafterHost for HybridEngine {
    fn dflash_slot(&self) -> &Option<Box<DflashState>> {
        &self.dflash
    }

    fn dflash_slot_mut(&mut self) -> &mut Option<Box<DflashState>> {
        &mut self.dflash
    }

    fn drafter_kernels(&self) -> &KernelSet {
        &self.kernels
    }

    fn drafter_widths(&self) -> DrafterWidths {
        DrafterWidths {
            hidden: self.widths.hidden,
            vocabulary: self.widths.vocabulary,
        }
    }

    /// On the Stream program a tap is the layer after its target's read ([`HybridEngine::stream_pass`]), so the last
    /// layer is no target.
    fn drafter_target_layers(&self) -> usize {
        self.plan.layers.len() - usize::from(self.runs_stream_program())
    }

    fn drafter_capture_rows(&self) -> usize {
        let pass = crate::placement::pass_rows(self.pass_chunk) as usize;
        if self.runs_stream_program() {
            pass.max(self.wide_pass.unwrap_or(0) as usize)
        } else {
            pass
        }
    }

    fn drafter_keep_cut_capture(&mut self, buffer: MetalBuffer) {
        self.keep_cut_capture(buffer);
    }

    fn drafter_pass_chunk(&self) -> u64 {
        self.pass_chunk
    }

    fn drafter_capture_at(&mut self, buffer: MetalBuffer) {
        self.capture_kept = buffer.byte_len() as u64;
        self.scratch.keep(CAPTURE, buffer);
    }

    fn drafter_stashes(&self) -> bool {
        true
    }

    fn drafter_keep_capture(&mut self, buffer: MetalBuffer) {
        self.scratch.keep_within(CAPTURE, buffer, self.capture_kept);
    }

    fn drafter_seats(&self) -> usize {
        self.pool.seats()
    }

    fn drafter_held(&self, seat: usize) -> usize {
        self.pool.held(seat)
    }

    fn drafter_verify_pending(&self, seat: usize) -> bool {
        self.pending.get(seat).is_some_and(Option::is_some)
    }

    fn drafter_ring_charge(&self, buffers: usize, bytes: usize) -> u64 {
        self.ring_charge(buffers, bytes)
    }

    fn drafter_room_for_rings(&mut self, device: &MetalDevice, charge: u64) -> AppleResult<()> {
        self.room_for_drafter_rings(device, charge)
    }

    fn drafter_hold_rings(&mut self, charge: u64) -> AppleResult<()> {
        self.hold_drafter_rings(false, charge)
    }

    fn drafter_pool_mut(&mut self) -> &mut crate::seats::SeatPool {
        &mut self.pool
    }

    fn drafter_rotary_position(&self, seat: usize, index: usize) -> usize {
        self.rotary_position(seat, index)
    }

    fn drafter_set_rows_mode(&mut self, on: bool) {
        self.rows_mode.set(on);
    }

    fn drafter_blocked(&self) -> Option<&'static str> {
        // The pass captures one list of layers: the dump's, while it records.
        self.dump.is_some().then_some(
            "--diagnostics dump-features captures the DSpine target layers; a DFlash drafter \
             is not attached beside it (write --drafter off)",
        )
    }

    fn drafter_product_view<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        weights: MetalView<'s>,
        format: BlockFormat,
        shape: (u32, u32, u32),
        tokens: u32,
        input: usize,
        output: usize,
        half: usize,
        convert: bool,
    ) -> AppleResult<()> {
        self.encode_product_view(
            batch, weights, format, shape, tokens, input, output, half, convert,
        )
    }

    fn drafter_head<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        arena: &ArenaView<'s>,
        rows: u32,
        words: Option<(u32, u32)>,
        input: usize,
        output: usize,
        half: usize,
        convert: bool,
    ) -> AppleResult<()> {
        let (head, answered) = match words {
            Some((first, count)) => (
                crate::engine::plane_rows(self.plan.head, first, count)?,
                count as usize,
            ),
            None => (self.plan.head, self.widths.vocabulary),
        };
        self.encode_product(
            batch,
            (arena, crate::engine::LayerSource::Arena),
            head,
            answered,
            rows,
            input,
            output,
            half,
            convert,
        )
    }

    fn drafter_embedding<'a>(
        &self,
        arena: &ArenaView<'a>,
        rows: usize,
    ) -> AppleResult<(GatherShape, MetalView<'a>)> {
        let gather = GatherShape::new(
            format_of(self.plan.embedding_kind)?,
            narrow(self.widths.vocabulary, "vocabulary")?,
            narrow(self.widths.hidden, "width")?,
            narrow(rows, "rows")?,
        )?
        .with_group_shift(self.embedding_group_shift)?;
        let offset = self.weights_base
            + usize::try_from(self.plan.embedding_offset).map_err(|_| AppleRefusal::OutOfRange)?;
        let table = arena.view(offset, gather.table_bytes())?;
        Ok((gather, table))
    }
}

impl HybridEngine {
    /// Takes the drafter away.
    pub(crate) fn detach_dflash(&mut self) {
        self.dflash = None;
        self.capture = None;
        self.drop_cut_capture();
        self.release_drafter_rings(false);
    }

    /// **Notes what the target chose after each row of a pass** (its greedy pick or its
    /// draw), per seat, replacing the seat's last record, for every drafter that drafts ahead.
    /// Only worth the scan beside other seats.
    pub(super) fn note_selected(&mut self, runs: &[(usize, usize, usize)], answers: &PassAnswers) {
        if self.pool.seats() < 2
            || (self.dflash.is_none() && self.mtp.is_none() && self.dspine.is_none())
        {
            return;
        }
        let mut chosen: Vec<(usize, Vec<(usize, u32)>)> = Vec::with_capacity(runs.len());
        let mut row = 0;
        for &(seat, first, count) in runs {
            let mut record = Vec::with_capacity(count);
            // Each row's token as the pass answered it (`PassAnswers::token`): its pick, its draw, or the greedy
            // rule over its logits; a row that held no number chose nothing.
            for offset in 0..count {
                let Some(token) = answers.token(row + offset) else {
                    break;
                };
                record.push((first + offset, token));
            }
            chosen.push((seat, record));
            row += count;
        }
        if let Some(state) = self.dflash.as_mut() {
            for (seat, record) in &chosen {
                if let Some(slot) = state.selected.get_mut(*seat) {
                    slot.clone_from(record);
                }
            }
        }
        self.mtp_note_selected(&chosen);
        self.dspine_note_selected(&chosen);
    }

    /// Tests: the rows the attached drafter's planned follows hold, not yet run (DSpine or DFlash).
    #[cfg(test)]
    pub(crate) fn drafter_planned_rows(&self) -> usize {
        self.dspine_planned_rows() + self.dflash.as_ref().map_or(0, |state| state.pending.rows)
    }

    /// **Tests: `seat`'s drafter context as its ring holds it** ([`DflashDrive::dflash_context_of`]).
    #[cfg(test)]
    pub(crate) fn dflash_context_bytes(
        &mut self,
        device: &MetalDevice,
        seat: usize,
    ) -> Option<Vec<u8>> {
        self.dflash_context_of(device, seat)
    }

    /// Tests: the ring of the DFlash pool `seat` holds, how many rings the pool has, and the
    /// positions of `seat`'s context the drafter holds (`None` unknown).
    #[cfg(test)]
    pub(crate) fn dflash_ring_of(&self, seat: usize) -> (Option<usize>, usize, Option<usize>) {
        self.dflash.as_ref().map_or((None, 0, None), |state| {
            (state.ring_of(seat), state.rings(), state.held_at(seat))
        })
    }

    /// **Tests: what a chained round's follow may never make** (the review of dd18917d1): the rings cut, their
    /// allocated bytes, and the stash's allocated bytes (zero none).
    #[cfg(test)]
    pub(crate) fn dflash_footprint(&self) -> (usize, u64, usize) {
        self.dflash.as_ref().map_or((0, 0, 0), |state| {
            (
                state.rings_cut(),
                state.ring_allocated_bytes(),
                state.stash.as_ref().map_or(0, MetalBuffer::allocated_bytes),
            )
        })
    }

    /// Tests: the positions a DFlash ring holds, and the logical position `seat`'s ring row zero holds.
    #[cfg(test)]
    pub(crate) fn dflash_ring_window(&self, seat: usize) -> (usize, usize) {
        self.dflash.as_ref().map_or((0, 0), |state| {
            (state.ring, state.base.get(seat).copied().unwrap_or(0))
        })
    }

    /// Tests: `seat` asked a draft (the host's ask, as `dflash_draft_one` notes it), with no draft made.
    #[cfg(test)]
    pub(crate) fn drafter_note_asked(&mut self, seat: usize) {
        let seats = self.drafter_seats();
        if let Some(state) = self.dflash.as_mut() {
            tenta_pool_runtime::draft_contexts::note_asked(&mut state.feed, seats, seat);
        }
    }

    /// Tests: runs the DFlash drafter's planned follows now.
    #[cfg(test)]
    pub(crate) fn drafter_flush(&mut self, device: &MetalDevice) {
        self.dflash_flush(device);
    }

    /// Tests (diagnostic): starts `seat`'s DFlash context again at `position` (after passes that captured nothing).
    #[cfg(test)]
    pub(crate) fn drafter_restart_at(&mut self, seat: usize, position: usize) {
        self.dflash_start_at(seat, position);
    }

    /// Tests (diagnostic): what the attached DFlash drafter's work in a pass is cut to ([`DflashCost`]).
    #[cfg(test)]
    pub(crate) fn drafter_cost(&mut self, cost: DflashCost) {
        if let Some(state) = self.dflash.as_mut() {
            state.cost = cost;
        }
    }

    /// Tests: every follow of the attached drafter (DSpine or DFlash) runs at once.
    #[cfg(test)]
    pub(crate) fn drafter_stash_off(&mut self, off: bool) {
        self.dspine_stash_off(off);
        if let Some(state) = self.dflash.as_mut() {
            state.stash_off = off;
        }
    }

    /// Tests: the prompt passes the drafter passed over (ABI 48).
    #[cfg(test)]
    pub(crate) fn drafter_passed_over(&self) -> u64 {
        self.passed_over
    }

    /// **The host's gate let `seat`'s request go** (ABI 86): the DFlash drafter's own rule
    /// ([`DflashDrive::dflash_let_go`]), and for a DSpine or an MTP head the engine's mark (the review of `8bdb5ba7b`,
    /// High 5): the head's proposals made ahead are dropped now, no ask drafts for the seat and no other seat's pass drafts
    /// ahead for it ([`Self::drafting_let_go_of`]), and the next pass that carries it lets the head's context go
    /// ([`Self::heads_let_go_at_pass`]), until its next request starts. A seat past the pool's changes nothing.
    pub(crate) fn let_go_drafting(&mut self, seat: usize) {
        self.dflash_let_go(seat);
        if seat >= self.pool.seats() || (self.dspine.is_none() && self.mtp.is_none()) {
            return;
        }
        if self.drafting_let_go.len() <= seat {
            self.drafting_let_go.resize(seat + 1, false);
        }
        self.drafting_let_go[seat] = true;
        self.dspine_let_go(seat);
        self.mtp_let_go(seat);
    }

    /// **Whether the host's gate let `seat` go and its next request has not started**, for any head that drafts: the
    /// engine's mark (a DSpine or an MTP head) or the DFlash drafter's own.
    pub(crate) fn drafting_let_go_of(&self, seat: usize) -> bool {
        self.drafting_let_go.get(seat).copied().unwrap_or(false) || self.dflash_let_go_of(seat)
    }

    /// **The engine's let-go marks at a pass of `runs` (`(seat, first)`)**: a run from position zero is its seat's next
    /// request, which clears the mark; every other marked seat's head context goes here, the pass's own boundary (its
    /// ring back to the pool, the MTP head's cache and its charge), and the seat is answered so the caller follows the
    /// pass's other seats alone.
    pub(super) fn heads_let_go_at_pass(
        &mut self,
        runs: impl IntoIterator<Item = (usize, usize)>,
    ) -> Vec<usize> {
        let mut gone = Vec::new();
        for (seat, first) in runs {
            if !self.drafting_let_go.get(seat).copied().unwrap_or(false) {
                continue;
            }
            if first == 0 {
                self.drafting_let_go[seat] = false;
                continue;
            }
            if !gone.contains(&seat) {
                self.dspine_reset(seat);
                self.mtp_reset(seat);
                gone.push(seat);
            }
        }
        gone
    }

    /// **Clears `seat`'s let-go mark** (its seat cleared or retired: its next request starts from nothing).
    pub(super) fn clear_let_go(&mut self, seat: usize) {
        if let Some(mark) = self.drafting_let_go.get_mut(seat) {
            *mark = false;
        }
    }

    /// **Where the prompt the seat's next prefill call belongs to ends** (ABI 48).
    pub(crate) fn note_prompt_end(&mut self, seat: usize, prompt_end: Option<usize>) {
        self.prompt_end = prompt_end.map(|end| (seat, end));
        self.dflash_note_prompt_end(seat, prompt_end);
    }

    /// **Whether the attached drafter may pass over a prompt pass** of `count` positions of `seat`
    /// from `first`, for a prompt ending at `prompt_end` (ABI 48, as AMD's `passes_over`): the seat's
    /// context stands at the pass's start, and nothing the pass would append is in the ring's window
    /// once the prompt ends (`first + count + ring <= prompt_end`), so the window at the prompt's end
    /// is the same whether it ran or not.
    pub(super) fn drafter_passes_over(
        &self,
        seat: usize,
        first: usize,
        count: usize,
        prompt_end: usize,
    ) -> bool {
        let (held, ring) = if let Some(state) = self.dspine.as_ref() {
            (state.held_at(seat), state.ring_positions())
        } else if let Some(state) = self.dflash.as_ref() {
            (state.held.get(seat).copied().flatten(), state.ring)
        } else {
            return false;
        };
        held == Some(first)
            && tenta_pool_runtime::draft_contexts::ring_passes_over(first, count, prompt_end, ring)
    }

    /// **A prompt pass the drafter passes over** (ABI 48): its ring bookkeeping moves as a follow
    /// would move it (the ring taken, the window placed, `held` at the pass's end) and nothing is
    /// captured or appended.
    pub(super) fn drafter_pass_over(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        first: usize,
        count: usize,
    ) {
        if self.dspine.is_some() {
            self.dspine_pass_over(device, seat, first, count);
            return;
        }
        if self.dflash.is_none() {
            return;
        }
        self.dflash_flush(device);
        self.dflash_make_rings_for(device, &[seat]);
        let seats = self.dflash.as_ref().map_or(0, |state| state.held.len());
        for (from, to) in follow_windows(self.drafter_pass_chunk(), count) {
            let run = DflashRun {
                seat,
                first: first + from,
                count: to - from,
                row: 0,
            };
            let mut scratch = DflashPending::for_seats(seats);
            scratch.reach(run.count);
            // A single run places rows only if the seat has a ring and its history is complete.
            if !matches!(self.dflash_plan(&[run], 0, &mut scratch), Ok(true)) {
                if let Some(state) = self.dflash.as_mut()
                    && let Some(held) = state.held.get_mut(seat)
                {
                    *held = None;
                }
                break;
            }
        }
    }

    /// **Lets the attached DFlash drafter's context follow a chained round just enqueued** (2026-12-15), `runs` as
    /// [`Self::follow_drafter`]'s: the seats' feed notes move, and a round whose taps went to the stash has its follows
    /// planned with no wait ([`Self::dflash_follow_stashed_waiting`]), run with the passes planned beside them once the
    /// host flushes outside a chain. A round that captured anywhere else (never, past [`Self::dflash_chain_follows_unwaited`])
    /// leaves its seats' contexts unknown.
    pub(super) fn follow_drafter_chained(
        &mut self,
        device: &MetalDevice,
        runs: &[(usize, usize, usize, usize)],
    ) {
        if self.dflash.is_none() {
            return;
        }
        self.dflash_note_pass(runs);
        let follow: Vec<DflashRun> = runs
            .iter()
            .map(|&(seat, first, count, row)| DflashRun {
                seat,
                first,
                count,
                row,
            })
            .collect();
        match self.capture_stash.take() {
            Some(at) => self.dflash_follow_stashed_waiting(device, &follow, at, false),
            None if self.capture.is_some() => {
                if let Some(state) = self.dflash_slot_mut().as_mut() {
                    for run in &follow {
                        if let Some(held) = state.held.get_mut(run.seat) {
                            *held = None;
                        }
                    }
                }
            }
            None => {}
        }
    }

    /// **Lets the attached drafter's context follow a pass that just ran** (a DFlash or a DSpine
    /// drafter's), from the rows it captured; a context that cannot (the pass was out of order, or
    /// a command failed) is forgotten and the target is none the worse.
    pub(super) fn follow_drafter(
        &mut self,
        device: &MetalDevice,
        runs: &[(usize, usize, usize, usize)],
    ) {
        self.dflash_note_pass(runs);
        // a seat the gate let go is followed by no DSpine head: its context goes at this pass
        let gone = if self.dspine.is_some() {
            self.heads_let_go_at_pass(runs.iter().map(|run| (run.0, run.1)))
        } else {
            Vec::new()
        };
        let kept: Vec<(usize, usize, usize, usize)>;
        let runs = if gone.is_empty() {
            runs
        } else {
            kept = runs
                .iter()
                .copied()
                .filter(|run| !gone.contains(&run.0))
                .collect();
            kept.as_slice()
        };
        if let Some(at) = self.capture_stash.take() {
            if self.dspine.is_some() {
                self.follow_dspine_stashed(device, runs, at);
            } else if self.dflash_slot().is_some() {
                let follow: Vec<DflashRun> = runs
                    .iter()
                    .map(|&(seat, first, count, row)| DflashRun {
                        seat,
                        first,
                        count,
                        row,
                    })
                    .collect();
                self.dflash_follow_stashed(device, &follow, at);
            }
            return;
        }
        let Some(captured) = self.capture.take() else {
            return;
        };
        if self.dspine.is_some() {
            self.follow_dspine(device, runs, captured);
            return;
        }
        self.follow_dflash_runs(device, runs, captured);
    }
}

/// **Each request's proposals from the picks' whole records** (`want` a request, in request order; a record is the
/// token, its row's count of words above negative infinity, the value's bits and a zero word): a request's tokens up to
/// its first row that names no token (`GreedyPickRepr::NONE_TOKEN`, a row of nothing but NaN) or has no word above
/// negative infinity (every other word NaN, masked or `-inf`: its pick is the first such word, which may be a word the
/// mask wrote out), which ends its draft; nothing past it is proposed.
pub(crate) fn proposals_of(records: &[u8], want: usize, requests: usize) -> Vec<Vec<u32>> {
    records
        .as_chunks::<16>()
        .0
        .chunks(want.max(1))
        .take(requests)
        .map(|rows| {
            rows.iter()
                .map(|record| {
                    let word = |at: usize| {
                        u32::from_le_bytes([
                            record[at],
                            record[at + 1],
                            record[at + 2],
                            record[at + 3],
                        ])
                    };
                    (word(0), word(4))
                })
                .take_while(|&(token, above)| {
                    token != tenta_device::plugin::repr::GreedyPickRepr::NONE_TOKEN && above > 0
                })
                .map(|(token, _)| token)
                .collect()
        })
        .collect()
}

/// The first `count` floats of little-endian bytes.
fn f32s(bytes: &[u8], count: usize) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .take(count)
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

#[cfg(test)]
mod selector_tests {
    use super::*;
    use crate::test_support::top_candidates;

    /// **A DFlash request's proposals end at its first row that names no token** (a row of nothing but NaN picks
    /// `GreedyPickRepr::NONE_TOKEN`) **or has no word above negative infinity** (word 0 masked beside nothing but NaN or
    /// `-inf`: the pick names word 0 with a count of zero): nothing past it is proposed, no token is made up for it,
    /// and the other requests keep their own whole drafts.
    ///
    /// **Mutation.** Propose token 0 (or skip over) a no-token row, propose a row with no candidate, or read past a
    /// request's own `want` rows: this fails.
    #[test]
    fn a_dflash_draft_ends_at_its_first_row_that_names_no_token() {
        let none = tenta_device::plugin::repr::GreedyPickRepr::NONE_TOKEN;
        let records = |words: &[(u32, u32)]| -> Vec<u8> {
            words
                .iter()
                .flat_map(|&(token, above)| [token, above, 0, 0])
                .flat_map(u32::to_le_bytes)
                .collect()
        };
        let words: Vec<(u32, u32)> = [5, 6, 7, 8, 9, none, 10, 11, none, 12, 13, 14]
            .iter()
            .map(|&token| (token, u32::from(token != none)))
            .collect();
        let bytes = records(&words);
        assert_eq!(
            proposals_of(&bytes, 4, 3),
            vec![vec![5, 6, 7, 8], vec![9], Vec::<u32>::new()],
            "whole, cut after one row, cut at its first row"
        );
        assert_eq!(
            proposals_of(&bytes, 3, 4),
            vec![vec![5, 6, 7], vec![8, 9], vec![10, 11], vec![12, 13, 14]]
        );
        assert_eq!(
            proposals_of(&bytes[..16 * 6], 6, 1),
            vec![vec![5, 6, 7, 8, 9]]
        );
        // a row whose pick names word 0 with nothing above negative infinity (the masked word 0) ends its draft
        let degenerate = records(&[(5, 9), (0, 0), (7, 9), (0, 0), (8, 3), (9, 3)]);
        assert_eq!(
            proposals_of(&degenerate, 3, 2),
            vec![vec![5], vec![]],
            "cut at the row with no candidate"
        );
    }

    /// **The candidates are each row's sixteen largest logits, largest first, the lower index first
    /// among equals**, and the walk is the reference's greedy path: each row's choice conditions
    /// the next row's predecessor, and the bilinear term can overrule the logits.
    #[test]
    fn the_selector_takes_the_top_sixteen_and_walks_the_greedy_path() {
        let (vocabulary, rank, want) = (64_usize, 4_usize, 3_usize);
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut uniform = || (next() % 2001) as f32 / 1000.0 - 1.0;
        let logits: Vec<f32> = (0..want * vocabulary).map(|_| 4.0 * uniform()).collect();
        let (indices, values) = top_candidates(&logits, vocabulary, want);
        for row in 0..want {
            let mut order: Vec<usize> = (0..vocabulary).collect();
            order.sort_by(|a, b| {
                logits[row * vocabulary + b]
                    .total_cmp(&logits[row * vocabulary + a])
                    .then(a.cmp(b))
            });
            for k in 0..SELECTOR_TOP_K {
                assert_eq!(indices[row * SELECTOR_TOP_K + k] as usize, order[k]);
                assert_eq!(
                    values[row * SELECTOR_TOP_K + k],
                    logits[row * vocabulary + order[k]]
                );
            }
        }
        let bf16 = |value: f32| (value.to_bits() >> 16) as u16;
        let table = |uniform: &mut dyn FnMut() -> f32| -> Vec<u8> {
            (0..vocabulary * rank)
                .flat_map(|_| bf16(3.0 * uniform()).to_le_bytes())
                .collect()
        };
        let predecessor = table(&mut uniform);
        let successor = table(&mut uniform);
        let hidden: Vec<f32> = (0..want * rank).map(|_| uniform()).collect();
        let paths = tenta_pool_runtime::selector::walk_paths(
            &[5],
            want,
            rank,
            (&indices, &values),
            &hidden,
            (&predecessor, &successor),
        );
        let widen = |bits: &[u8], token: usize, r: usize| {
            let at = 2 * (token * rank + r);
            f64::from(f32::from_bits(
                u32::from(u16::from_le_bytes([bits[at], bits[at + 1]])) << 16,
            ))
        };
        let mut previous = 5_usize;
        for (row, chosen) in paths[0].iter().enumerate() {
            let score = |k: usize| {
                let candidate = indices[row * SELECTOR_TOP_K + k] as usize;
                f64::from(values[row * SELECTOR_TOP_K + k])
                    + (0..rank)
                        .map(|r| {
                            widen(&predecessor, previous, r)
                                * f64::from(hidden[row * rank + r])
                                * widen(&successor, candidate, r)
                        })
                        .sum::<f64>()
            };
            let best = (0..SELECTOR_TOP_K)
                .fold(0, |best, k| if score(k) > score(best) { k } else { best });
            assert_eq!(*chosen, indices[row * SELECTOR_TOP_K + best]);
            previous = *chosen as usize;
        }
    }
}
