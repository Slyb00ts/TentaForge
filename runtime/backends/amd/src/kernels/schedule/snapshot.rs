// =============================================================================
// File: snapshot.rs
// Description: Prefix blocks shared between seats of the hybrid engine, and the recurrent-state
//              snapshots that make a shared prefix usable by a seat that cannot rewind (ADR-0052,
//              ADR-0053): a seat's state and convolution window at a chunk-grid position, copied
//              by the card into a host page and back into another seat.
// Example: engine.take_snapshot(seat, 2048, handle)?; engine.restore_snapshot(other, handle)?;
// =============================================================================

//! **Why a seat needs more than blocks.** A recurrent layer folds every position the seat took and
//! gives none back. The sixteen attention layers' key/value blocks of a prefix are shareable exactly
//! as the dense engine's are, but a seat attached to them alone would stand at the prefix's end with
//! the state of position zero. So a published prefix of this engine is the blocks **and** a page: the
//! seat's state and window at exactly that position ([`ScheduleEngine::take_snapshot`]). An attach
//! maps the blocks and copies the page into the attaching seat's own state
//! ([`ScheduleEngine::restore_snapshot`]); the seat then continues on the cold run's chunk grid, from
//! the cold run's state, over the cold run's key/value bytes.
//!
//! **Where a page lives.** Host memory (`MemoryKind::HostData`, as the dense engine parks prefixes),
//! written and read by the card's copy program: about 150 MiB a seat on one card, which the card's
//! pool cannot spare (ADR-0053 decision 1). A page given back is kept for the next snapshot rather
//! than released, up to what the owner of the budget keeps ([`ScheduleEngine::trim_spare_pages`]).
//!
//! **What a page holds on a card of a tensor group**: the value heads this card owns of every
//! recurrent layer's state ([`ScheduleEngine::owned_heads`]) and the whole window, which every card
//! keeps whole. Since TF-P02-099 such a card holds the state of those heads alone
//! (`ScheduleEngine::state_heads`), so the page is one run of the seat's held state: the same bytes,
//! in the same order (layer by layer, the owned heads of each), as the run a layer it copied from a
//! state of every head, and a page or a transfer image of either layout is the other's.
//!
//! **And the drafter's context, on the card that holds a DFlash drafter** (ADR-0053 amendment of
//! 2026-10-25): after the window, every drafter layer's keys and values of the newest
//! [`crate::kernels::dflash::RING_SNAPSHOT_POSITIONS`] positions the seat's window holds before the
//! snapshot — every key a draft there or later can reach. A seat restored from the page drafts
//! over the cold run's context instead of an empty one. The section has one size; how many of its
//! positions a page carries (none when the seat's drafter context did not stand at the snapshot)
//! is held beside the page and written into a transfer image's header.

use std::collections::BTreeMap;
use std::io;

use crate::kernels::transfer::StreamOf;
use crate::memory::{MemoryBuffer, MemoryKind};

use super::{COPY_GRANULE, ScheduleEngine, copy_dispatch, refused};

/// **One run of a seat's state or window a page holds**: where it starts in its buffer and how many
/// bytes it spans. Always a whole number of the copy program's granules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PageRun {
    pub(crate) offset: usize,
    pub(crate) bytes: usize,
}

/// **The layout of one seat's page**: the state's runs, then the window's, back to back in the
/// page in that order, and the page's whole length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PageLayout {
    pub(crate) states: Vec<PageRun>,
    pub(crate) window: PageRun,
    /// The drafter section's bytes, at the page's end; zero on a card with no drafter.
    pub(crate) ring: usize,
    pub(crate) bytes: usize,
}

impl PageLayout {
    /// Where the drafter section starts in the page.
    pub(crate) const fn ring_offset(&self) -> usize {
        self.bytes - self.ring
    }

    /// **The runs every copy into the page writes**, each behind the one before from the page's start to the drafter
    /// section: where it goes in the page, and the seat's run it is.
    pub(crate) fn runs(&self) -> impl Iterator<Item = (usize, PageRun)> {
        let mut at = 0;
        self.states
            .iter()
            .copied()
            .chain([self.window])
            .map(move |run| {
                let to = at;
                at += run.bytes;
                (to, run)
            })
    }
}

/// **The shape a page is laid out from**, the engine's figures named so a test reaches the rule
/// without a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PageShape {
    /// The seat's recurrence slot ([`ScheduleEngine::recurrence_slot`], its own half).
    pub(crate) slot: usize,
    pub(crate) recurrent_layers: usize,
    /// Elements of one layer's state of one seat: every value head's `state x state` the card's
    /// state buffer holds (its own heads' alone on a rank that holds those only, TF-P02-099).
    pub(crate) state_span: usize,
    /// Elements of one value head's `state x state`.
    pub(crate) head_elements: usize,
    /// Elements of one layer's window of one seat.
    pub(crate) window_span: usize,
    /// Elements of a routed stream's n-gram history past the windows (zero for any other model).
    pub(crate) history: usize,
    /// The value heads this card owns, `(first, count)`, or `None` for all of them.
    pub(crate) owned: Option<(usize, usize)>,
    /// The drafter section's bytes ([`crate::kernels::dflash::DFlashDrafter::ring_snapshot_bytes`]),
    /// zero on a card with no drafter.
    pub(crate) ring: usize,
    /// The bytes the engine's records are rounded to ([`super::RecordLayout::align`]): a page where
    /// they are backed at the cut, the card's granule where each is mapped alone.
    pub(crate) record_align: u64,
}

/// **Lays out one seat's page**, or refuses a shape the copy program cannot move whole: a run that
/// is not a whole number of [`COPY_GRANULE`] bytes would be copied short, and a page that is short is
/// a state that answers wrongly.
pub(crate) fn page_layout(shape: PageShape) -> Result<PageLayout, String> {
    let element = 4_usize;
    let whole = |bytes: usize| bytes.is_multiple_of(COPY_GRANULE) && bytes > 0;
    let layer_bytes = shape
        .state_span
        .checked_mul(element)
        .ok_or_else(|| "a state too wide to address".to_owned())?;
    // where the slot's record sits in the records buffer: only the stride reads the slot count
    let records = super::RecordLayout::new(
        shape.slot.saturating_add(1),
        shape.recurrent_layers,
        shape.state_span,
        shape.window_span,
        shape.record_align,
    )
    .with_history(shape.history);
    let offset = |at: u64| usize::try_from(at).map_err(|_| "a state slot too far to address");
    let seat_states = offset(records.state(shape.slot, 0))?;
    let states = match shape.owned {
        // One run: the seat's every layer, contiguous (a record is states first).
        None => vec![PageRun {
            offset: seat_states,
            bytes: shape.recurrent_layers * layer_bytes,
        }],
        // A run a layer: the card's own heads of that layer.
        Some((first, heads)) => (0..shape.recurrent_layers)
            .map(|layer| PageRun {
                offset: seat_states + layer * layer_bytes + first * shape.head_elements * element,
                bytes: heads * shape.head_elements * element,
            })
            .collect(),
    };
    // **The windows' run rounded up to whole granules** (a routed stream's sparse rings end on a half granule): the
    // round-up copies bytes of the record's tail, which no kernel writes, and stays inside the slot's stride.
    let window = PageRun {
        offset: offset(records.window(shape.slot, 0))?,
        bytes: records.windows_run_bytes(),
    };
    let record_end = records.slot(shape.slot) + records.stride();
    if (window.offset + window.bytes) as u64 > record_end {
        return Err(format!(
            "a recurrent snapshot's window run of {} bytes would reach past its record's stride of {}",
            window.bytes,
            records.stride()
        ));
    }
    if shape.recurrent_layers == 0
        || !states.iter().all(|run| whole(run.bytes))
        || !whole(window.bytes)
        || !shape.ring.is_multiple_of(COPY_GRANULE)
    {
        return Err(format!(
            "a recurrent snapshot moves whole copy granules of {COPY_GRANULE} bytes, and this \
             shape's state or window is not one"
        ));
    }
    let bytes = states.iter().map(|run| run.bytes).sum::<usize>() + window.bytes + shape.ring;
    Ok(PageLayout {
        states,
        window,
        ring: shape.ring,
        bytes,
    })
}

/// **What a snapshot page is to the store**: host memory the card copies into and out of, which the
/// store zeroes before it frees it. `MemoryBuffer` in the engine; a counting page in the
/// tests, so the store's rules are reached without a card.
pub(crate) trait PageBuffer {
    fn page_size(&self) -> usize;
    fn page_va(&self) -> u64;
    fn zero_page(&mut self) -> io::Result<()>;
}

impl PageBuffer for MemoryBuffer {
    fn page_size(&self) -> usize {
        self.size()
    }

    fn page_va(&self) -> u64 {
        self.va()
    }

    fn zero_page(&mut self) -> io::Result<()> {
        self.zero()
    }
}

/// **The pages this engine holds, by prefix handle, and the ones given back for reuse.**
///
/// **No page is freed, and none is held again, with a former state in it** (critic L7): a page given
/// back says what is left in it ([`SparePage`]); the next copy writes its state and window whole and
/// has the drafter positions behind its own zeroed ([`SparePage::stale_positions`]), and a trim, or the
/// store's own end, zeroes the page before it is freed. Nothing reads a spare page. Zeroing it whole as
/// it was given back took about 14 ms of the driver's thread for Qwen3.8 27B's 157 MB at every
/// publication once the store was full (one R9700, 2026-12-25).
#[derive(Debug)]
pub(crate) struct SnapshotPages<P: PageBuffer = MemoryBuffer> {
    held: BTreeMap<u64, HeldPage<P>>,
    spare: Vec<SparePage<P>>,
}

/// A page that holds nothing any more, or nothing yet, and what a former copy left in it.
#[derive(Debug)]
pub(crate) struct SparePage<P> {
    pub(crate) buffer: P,
    /// The layout's bytes of the last copy into it, zero for a page fresh from the system, which is zero.
    bytes: usize,
    /// The drafter positions that copy carried.
    ring: usize,
}

impl<P> SparePage<P> {
    /// **How many drafter positions a former copy may have left in the slots of a page of `bytes`**: what it
    /// carried, and a whole section's under another layout.
    const fn stale_positions(&self, bytes: usize) -> usize {
        if self.bytes == 0 {
            0
        } else if self.bytes == bytes {
            self.ring
        } else {
            crate::kernels::dflash::RING_SNAPSHOT_POSITIONS
        }
    }
}

impl<P: PageBuffer> Default for SnapshotPages<P> {
    fn default() -> Self {
        Self {
            held: BTreeMap::new(),
            spare: Vec::new(),
        }
    }
}

/// **The store's end frees no page with a state in it either** (the engine dropped with its model): the pages
/// still held go back first.
impl<P: PageBuffer> Drop for SnapshotPages<P> {
    fn drop(&mut self) {
        for (_, page) in std::mem::take(&mut self.held) {
            self.give_back(page.buffer, page.bytes, page.ring);
        }
        self.trim(0);
    }
}

/// One page, the position its seat stood at, and how many positions of the seat's drafter context
/// its drafter section carries.
#[derive(Debug)]
struct HeldPage<P> {
    buffer: P,
    /// **The page's slot while it is held** ([`SnapshotPages::hold`]): the record a transfer names
    /// it by ([`super::SNAPSHOT_PAGES`]), the lowest no other held page has, kept until it is given
    /// back.
    slot: u32,
    positions: usize,
    ring: usize,
    /// The page layout's bytes when it was taken: a drafter attached or given back since changes
    /// the layout, and a page of another layout is not exported, and its drafter section not read.
    bytes: usize,
}

impl<P: PageBuffer> SnapshotPages<P> {
    /// **Makes sure a spare page of at least `bytes` is there**, allocating one with `allocate` when
    /// not. Asked of every card before any card moves (critic M1), so a failed allocation is a miss
    /// that moved nothing, never a refusal half way through a group.
    pub(crate) fn stage(
        &mut self,
        bytes: usize,
        allocate: impl FnOnce(usize) -> io::Result<P>,
    ) -> io::Result<()> {
        if self
            .spare
            .iter()
            .any(|page| page.buffer.page_size() >= bytes)
        {
            return Ok(());
        }
        self.spare.push(SparePage {
            buffer: allocate(bytes)?,
            bytes: 0,
            ring: 0,
        });
        Ok(())
    }

    /// **Allocates spare pages of `bytes` until there are `count`**, or until the system has no more. A later
    /// [`Self::stage`] asks again then.
    pub(crate) fn fill(
        &mut self,
        count: usize,
        bytes: usize,
        mut allocate: impl FnMut(usize) -> io::Result<P>,
    ) {
        while self.spare.len() < count {
            let Ok(buffer) = allocate(bytes) else { return };
            self.spare.push(SparePage {
                buffer,
                bytes: 0,
                ring: 0,
            });
        }
    }

    /// A staged spare page of at least `bytes`, taken out, or `None`.
    pub(crate) fn take_spare(&mut self, bytes: usize) -> Option<SparePage<P>> {
        let index = self
            .spare
            .iter()
            .position(|page| page.buffer.page_size() >= bytes)?;
        Some(self.spare.swap_remove(index))
    }

    /// **A page that holds nothing any more goes back as a spare**, with what the last copy into it, of
    /// `bytes` and `ring` drafter positions, left there.
    pub(crate) fn give_back(&mut self, buffer: P, bytes: usize, ring: usize) {
        self.spare.push(SparePage {
            buffer,
            bytes,
            ring,
        });
    }

    /// The position `handle`'s page stands at.
    pub(crate) fn positions_of(&self, handle: u64) -> Option<usize> {
        self.held.get(&handle).map(|page| page.positions)
    }

    /// **Holds `buffer` under `handle` in the lowest slot no held page has** (a handle held already
    /// keeps its slot; `admit_snapshot` refuses a handle that holds a page, so none is replaced).
    pub(crate) fn hold(
        &mut self,
        handle: u64,
        buffer: P,
        positions: usize,
        ring: usize,
        bytes: usize,
    ) {
        let slot = match self.held.get(&handle) {
            Some(page) => page.slot,
            None => {
                let taken: std::collections::BTreeSet<u32> =
                    self.held.values().map(|page| page.slot).collect();
                (0..).find(|slot| !taken.contains(slot)).unwrap_or(u32::MAX)
            }
        };
        self.held.insert(
            handle,
            HeldPage {
                buffer,
                slot,
                positions,
                ring,
                bytes,
            },
        );
    }

    /// Where `handle`'s page is.
    pub(crate) fn va_of(&self, handle: u64) -> Option<u64> {
        self.held.get(&handle).map(|page| page.buffer.page_va())
    }

    /// The slot `handle`'s page is held in.
    pub(crate) fn slot_of(&self, handle: u64) -> Option<u32> {
        self.held.get(&handle).map(|page| page.slot)
    }

    /// **Every held page by its slot**: its address and bytes, the records a transfer's resolve
    /// reads ([`super::RecordArena::Pages`]).
    pub(crate) fn pages(&self) -> std::collections::BTreeMap<u32, (u64, u64)> {
        self.held
            .values()
            .map(|page| {
                (
                    page.slot,
                    (page.buffer.page_va(), page.buffer.page_size() as u64),
                )
            })
            .collect()
    }

    /// How many drafter positions `handle`'s page carries, when it was taken under a layout of
    /// `bytes` (none under another).
    pub(crate) fn ring_of(&self, handle: u64, bytes: usize) -> Option<usize> {
        self.held
            .get(&handle)
            .map(|page| if page.bytes == bytes { page.ring } else { 0 })
    }

    /// The layout bytes `handle`'s page was taken under.
    pub(crate) fn bytes_of(&self, handle: u64) -> Option<usize> {
        self.held.get(&handle).map(|page| page.bytes)
    }

    /// How many handles hold a page.
    pub(crate) fn held_count(&self) -> usize {
        self.held.len()
    }

    /// How many spare pages there are.
    #[cfg(test)]
    pub(crate) fn spare_count(&self) -> usize {
        self.spare.len()
    }

    /// **Gives `handle`'s page back** as a spare; `true` when it held one.
    pub(crate) fn release(&mut self, handle: u64) -> bool {
        match self.held.remove(&handle) {
            Some(page) => {
                self.give_back(page.buffer, page.bytes, page.ring);
                true
            }
            None => false,
        }
    }

    /// **Releases spare pages until at most `keep` remain**, each zeroed before it is freed where a
    /// state was copied into it.
    pub(crate) fn trim(&mut self, keep: usize) {
        while self.spare.len() > keep {
            if let Some(mut page) = self.spare.pop()
                && page.bytes > 0
            {
                let _zeroed = page.buffer.zero_page();
            }
        }
    }
}

/// **An import in progress on one card** (ABI 28 group 30, ABI 54 group 44): the seat, the blocks
/// its copies were planned on, and what the seat stands at once its state part landed.
#[derive(Debug)]
pub(crate) struct ImportTarget {
    index: usize,
    blocks: Vec<u32>,
    landing: StateLanding,
}

/// **An asynchronous import's chain on one card** (ABI 54 group 44, in windows since ABI 60): the seat,
/// its part's pieces planned at the chain's first window over the blocks they name, and (a prefix
/// image) what the seat stands at once the chain's last window landed. While it stands the seat is
/// held ([`ScheduleEngine::transfer_holds_seat`]): no spill, fill or relocation moves its blocks, so
/// every later window's copies write where the first window planned them.
#[derive(Debug)]
pub(crate) struct ImportChainCard {
    index: usize,
    pieces: Vec<crate::kernels::transfer::ImagePiece>,
    blocks: Vec<u32>,
    landing: Option<StateLanding>,
}

/// **What a seat stands at once a state restore's copies landed**: its positions, the drafter
/// positions carried into its window, and whether the drafter's ring pool was dry (the seat's
/// context then unknown until its next sequence).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StateLanding {
    index: usize,
    positions: usize,
    carried: usize,
    dry: bool,
}

/// **The pieces of an image's state part a restore plan's copies are**: every flat copy of the plan
/// from the page at `page` is the image range at `kv` plus its offset in the page, landing at its
/// destination, which the piece names as the record it lies in (`resolve`'s records arenas: the
/// seat's state record, a drafter ring; [`super::AmdResolve::record_place_of`]), so the copies name
/// places and resolve to the destination again at submit. The copy program moves whole workgroups
/// of quads and no more than the quads it is told, so a piece is exactly the bytes the program
/// moved. Sorted in image order.
fn restore_pieces(
    plan: &[crate::kernels::program::Dispatch],
    page: u64,
    kv: usize,
    resolve: &super::AmdResolve,
) -> io::Result<Vec<crate::kernels::transfer::ImagePiece>> {
    use crate::kernels::chunk::{COPY_QUAD_BYTES, COPY_QUADS_PER_WORKGROUP};
    let argument = |dispatch: &crate::kernels::program::Dispatch, at: usize| {
        dispatch
            .arguments
            .iter()
            .find(|(offset, _)| *offset == at)
            .map(|(_, value)| *value)
    };
    let mut pieces = Vec::with_capacity(plan.len());
    for dispatch in plan {
        let (Some(destination), Some(source), Some(quads)) = (
            argument(dispatch, 0),
            argument(dispatch, 8),
            argument(dispatch, 16),
        ) else {
            return Err(io::Error::other("a restore copy without its three words"));
        };
        if dispatch.program != crate::kernels::program::Program::CopyFlat || source < page {
            return Err(io::Error::other(
                "a restore plan step that is not a flat copy out of the page",
            ));
        }
        let moved = usize::try_from(quads)
            .map_err(io::Error::other)?
            .min(dispatch.workgroups as usize * COPY_QUADS_PER_WORKGROUP);
        if moved == 0 {
            continue;
        }
        let place = resolve.record_place_of(destination).ok_or_else(|| {
            io::Error::other("a restore copy that lands in no record this card resolves")
        })?;
        pieces.push(crate::kernels::transfer::ImagePiece {
            image: kv + usize::try_from(source - page).map_err(io::Error::other)?,
            place,
            bytes: moved * COPY_QUAD_BYTES,
        });
    }
    pieces.sort_by_key(|piece| piece.image);
    Ok(pieces)
}

impl ScheduleEngine {
    // ---- prefix blocks shared between seats (ADR-0052 decision 3, for this engine) -------------

    /// **Takes a prefix handle's reference on `seat`'s first `positions` positions**, a positive
    /// whole number of blocks the seat holds, and answers the physical blocks in order. They are
    /// frozen in the seat from here on: no step of this engine writes below them again.
    pub fn share_prefix(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
    ) -> io::Result<Vec<u32>> {
        let block = self.geometry.block_positions();
        if seat.index() >= self.seats() || positions == 0 || !positions.is_multiple_of(block) {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                "a published prefix is a positive whole number of cache blocks of a seat this \
                 engine holds",
            ));
        }
        self.pool
            .table
            .share(seat.index(), positions / block)
            .map_err(io::Error::other)
    }

    /// **Maps a prefix handle's `blocks` as the beginning of the empty `seat`**, and puts the row
    /// on the card. Nothing is copied; the seat's state is [`Self::restore_snapshot`]'s.
    pub fn adopt_prefix(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        blocks: &[u32],
    ) -> io::Result<()> {
        let region = seat.index();
        if region >= self.seats() {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                "an attached prefix names a cache region this engine does not hold",
            ));
        }
        let mapped = self
            .pool
            .table
            .adopt(region, blocks)
            .map_err(io::Error::other)?;
        if mapped.region() != region {
            return Err(io::Error::other(format!(
                "an attach to seat {region} was handed a row mapped for region {}",
                mapped.region()
            )));
        }
        if let Some(row) = mapped.to_send() {
            self.block_table.write(mapped.at(), row)?;
        }
        self.send_append_row()?;
        Ok(())
    }

    /// **Gives a prefix handle's references back**, answering how many blocks reached the free list.
    pub fn unshare_prefix(&mut self, blocks: &[u32]) -> io::Result<usize> {
        self.pool.table.unshare(blocks).map_err(io::Error::other)
    }

    /// **How many of `blocks` a handle is the last holder of**, and how many of `seat`'s blocks the
    /// seat is (ABI 26 `get_prefix_holding`).
    #[must_use]
    pub fn prefix_holding(
        &self,
        blocks: &[u32],
        seat: crate::kernels::chunk::Seat,
    ) -> (usize, usize) {
        (
            self.pool.table.last_held_of(blocks),
            self.pool.table.region_last_held(seat.index()).unwrap_or(0),
        )
    }

    /// Whether this engine's table shares blocks at all (a pool's, not a grid card's).
    #[must_use]
    pub fn shares_blocks(&self) -> bool {
        self.pool.table.shares()
    }

    /// **The positions of `seat` no step may write**: the frozen blocks a published or attached
    /// prefix holds.
    #[must_use]
    pub fn frozen_positions(&self, seat: crate::kernels::chunk::Seat) -> usize {
        self.pool.table.frozen_positions(seat.index()).unwrap_or(0)
    }

    /// **Refuses a step of `seat` whose first written position lies below its frozen blocks**
    /// (ADR-0052 decision 3): for a seat that cannot rewind, a restart at position zero over an
    /// attached prefix. The table's own refusal, so it crosses as a cache refusal, never as a lost
    /// device.
    pub(super) fn admit_unfrozen(&self, seat: usize, first: usize) -> io::Result<()> {
        let frozen = self.pool.table.frozen_positions(seat).unwrap_or(0);
        if first < frozen {
            return Err(io::Error::other(
                tenta_cache::CapacityRefusal::FrozenBlock {
                    region: seat,
                    block: first / self.geometry.block_positions().max(1),
                },
            ));
        }
        Ok(())
    }

    // ---- recurrent snapshots (ADR-0053) ------------------------------------------------------

    /// **The page layout of `seat`** on this card.
    pub(super) fn snapshot_layout(&self, seat: usize) -> io::Result<PageLayout> {
        let state = self.recurrence.state;
        page_layout(PageShape {
            // **A layout is asked of a seat that holds no slot yet** (the page size for the host's
            // budget is asked of seat zero before any seat runs): the slot is only where a copy
            // reads, and a copy is made of a seat that stands, which holds one.
            slot: self.state_pages.own(seat).unwrap_or(0),
            recurrent_layers: self.recurrent_layers,
            state_span: self.state_span(),
            head_elements: state * state,
            window_span: (self.recurrence.conv_kernel - 1) * self.recurrence.conv_channels(),
            history: super::stream_layer::shape_history_elements(&self.shape),
            // a card that holds its own heads' state alone (TF-P02-099) holds nothing else: its
            // page is the whole held state, one run, the same bytes in the same order
            owned: if self.state_heads.is_some() {
                None
            } else {
                self.owned_heads()
            },
            ring: self
                .drafter
                .as_deref()
                .map_or(0, crate::kernels::drafter::Drafter::ring_snapshot_bytes),
            record_align: self.record_layout().align(),
        })
        .map_err(|reason| refused(io::ErrorKind::Unsupported, reason))
    }

    /// **The host bytes one snapshot page of this card holds**: its owned state and its window.
    pub fn snapshot_page_bytes(&self) -> io::Result<u64> {
        self.snapshot_layout(0).map(|layout| layout.bytes as u64)
    }

    /// **The position grid a snapshot stands on**: the engine's prompt pass, so a seat attached at
    /// one continues on the chunk boundaries a cold prefill would use.
    #[must_use]
    pub fn snapshot_grid(&self) -> usize {
        self.chunk()
    }

    /// How many snapshot pages this card holds now.
    #[must_use]
    pub fn snapshots_held(&self) -> usize {
        self.snapshots.held_count()
    }

    /// **Whether `seat` may be snapshotted at `positions` now**, asked without moving anything —
    /// every rank of a tensor group is asked before the first copies: the seat stands exactly there
    /// (its state folded exactly `positions`, no verify waiting), `positions` is a positive whole
    /// number of blocks on the snapshot grid that the seat holds, the table shares, and the page
    /// lays out whole.
    pub fn admit_snapshot(
        &self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        handle: u64,
    ) -> io::Result<()> {
        let index = seat.index();
        let block = self.geometry.block_positions();
        let grid = self.snapshot_grid();
        let stands = self.state_positions.get(index).copied() == Some(positions);
        let held = self.pool.table.held(index).unwrap_or(0);
        if index >= self.seats()
            || positions == 0
            || grid == 0
            || !positions.is_multiple_of(grid)
            || !positions.is_multiple_of(block)
            || !stands
            || held < positions / block
            || self.pending.get(index).is_some_and(Option::is_some)
            || !self.pool.table.shares()
            || self.snapshots.held.contains_key(&handle)
            // a seat with image runs is never published (ADR-0065 slice S4a-1): its prefix key
            // names the image's placeholder tokens, not the image
            || !self.rope_is_plain(index)
        {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                format!(
                    "seat {index} cannot be snapshotted at {positions}: it must stand exactly \
                     there, on the {grid}-position grid, with no verify waiting"
                ),
            ));
        }
        self.snapshot_layout(index).map(|_| ())
    }

    /// **Stages a spare page for the next snapshot on this card** (critic M1): asked of every card
    /// of a group before any card moves, so an allocation the host's memory refuses is a miss.
    pub fn stage_snapshot_page(&mut self) -> io::Result<()> {
        let bytes = self.snapshot_layout(0)?.bytes;
        let context = self.runner.context();
        self.snapshots.stage(bytes, |bytes| {
            MemoryBuffer::allocate(context, bytes as u64, MemoryKind::HostData)
        })
    }

    /// **Copies `seat`'s state and window at `positions` into a page held under `handle`.**
    ///
    /// One submission of the copy program, card to host, complete on return, into the page
    /// [`Self::stage_snapshot_page`] staged — nothing is allocated here. A copy that failed gives the
    /// page back and holds nothing under the handle.
    pub fn take_snapshot(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        handle: u64,
    ) -> io::Result<()> {
        self.admit_snapshot(seat, positions, handle)?;
        let layout = self.snapshot_layout(seat.index())?;
        let spare = self.snapshots.take_spare(layout.bytes).ok_or_else(|| {
            refused(
                io::ErrorKind::InvalidInput,
                "a snapshot was taken with no page staged for it",
            )
        })?;
        let stale = spare.stale_positions(layout.bytes);
        let mut buffer = spare.buffer;
        let records = self.working.state_records.va();
        let page = buffer.va();
        let mut plan: Vec<_> = layout
            .runs()
            .enumerate()
            .map(|(index, (to, run))| {
                copy_dispatch(
                    page + to as u64,
                    records + run.offset as u64,
                    run.bytes,
                    index == 0,
                )
            })
            .collect();
        // **The drafter's context with the state** (ADR-0053 amendment of 2026-10-25): what the
        // seat's window holds before `positions`, when it stands there.
        let mut ring = 0;
        let copied = (|| {
            if layout.ring > 0
                && let Some(drafter) = self.drafter.as_deref()
            {
                ring = drafter.ring_snapshot_positions(seat.index(), positions);
                if ring > 0 {
                    plan.extend(drafter.ring_snapshot_plan(
                        seat.index(),
                        positions,
                        ring,
                        page + layout.ring_offset() as u64,
                    )?);
                }
            }
            for (offset, bytes) in
                crate::kernels::dflash::ring_section_left(layout.ring, ring, stale)
            {
                buffer.zero_range(layout.ring_offset() + offset, bytes)?;
            }
            self.runner.submit(&plan)
        })();
        if let Err(error) = copied {
            let left = crate::kernels::dflash::RING_SNAPSHOT_POSITIONS;
            self.snapshots.give_back(buffer, layout.bytes, left);
            return Err(error);
        }
        self.snapshots
            .hold(handle, buffer, positions, ring, layout.bytes);
        Ok(())
    }

    /// **Whether `handle`'s page may be restored into `seat` at `positions`**, asked without moving
    /// anything: the page is held at exactly those positions and the seat holds nothing.
    pub fn admit_restore(
        &self,
        seat: crate::kernels::chunk::Seat,
        handle: u64,
        positions: usize,
    ) -> io::Result<()> {
        let index = seat.index();
        if index >= self.seats()
            || self.snapshots.positions_of(handle) != Some(positions)
            || self.pool.table.held(index).unwrap_or(0) != 0
            || self.pending.get(index).is_some_and(Option::is_some)
            // a text prefix under image runs set ahead would turn them from the wrong rows
            || !self.rope_is_plain(index)
        {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                format!(
                    "snapshot {handle} cannot be restored into seat {index} at {positions}: the \
                     page must be held at exactly those positions and the seat hold nothing"
                ),
            ));
        }
        self.snapshot_layout(index).map(|_| ())
    }

    /// **Copies `handle`'s page into `seat`'s own state and window**, after clearing them, and
    /// answers the positions the seat's state now stands at. The seat's drafter context is the
    /// page's drafter section where it carries one, and starts empty there otherwise (ADR-0053
    /// decision 6 and its amendment of 2026-10-25); a draft made ahead for it is forgotten.
    pub fn restore_snapshot(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        handle: u64,
        positions: usize,
    ) -> io::Result<usize> {
        // The page only: the seat already maps the handle's blocks here (`adopt_prefix` runs
        // first), so [`Self::admit_restore`]'s empty seat is the caller's check, made before
        // anything moved.
        let index = seat.index();
        if !page_restorable(&RestoreState {
            page_positions: self.snapshots.positions_of(handle),
            positions,
            index,
            seats: self.seats(),
            held_blocks: self.pool.table.held(index).unwrap_or(0),
        }) {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                format!("snapshot {handle} is not held at {positions} for seat {index}"),
            ));
        }
        let page = self
            .snapshots
            .va_of(handle)
            .ok_or_else(|| refused(io::ErrorKind::NotFound, "a snapshot nobody holds"))?;
        let bytes = self.snapshot_layout(index)?.bytes;
        let ring = self.snapshots.ring_of(handle, bytes).unwrap_or(0);
        self.restore_state_from(index, page, positions, ring)
    }

    /// **Copies the page at `page` into seat `index`'s own state and window**, after clearing them,
    /// and answers the positions the seat's state now stands at: a held snapshot page, or an
    /// imported image's state part (ABI 28). The seat's drafter context is the page's `ring`
    /// carried positions where it carries any and this card's drafter takes the section, and
    /// starts empty there otherwise.
    fn restore_state_from(
        &mut self,
        index: usize,
        page: u64,
        positions: usize,
        ring: usize,
    ) -> io::Result<usize> {
        let (plan, landing) = self.state_restore_plan(index, page, positions, ring)?;
        self.runner.submit(&plan)?;
        self.state_landed(landing);
        Ok(positions)
    }

    /// **The copies that put a page at `page` into seat `index`'s own state and window**, after
    /// clearing them, and what the seat stands at once they land ([`Self::state_landed`]): the
    /// seat's record taken, its state cleared where the copies do not cover it, a drafter ring
    /// taken (and zeroed behind the queue's work) where the page carries the drafter's context. The
    /// plan is flat copies out of the page alone, so the same copies run on the compute queue (a
    /// held snapshot's restore) or as an import's pieces on the copy engine
    /// ([`restore_pieces`]), the same bytes either way.
    fn state_restore_plan(
        &mut self,
        index: usize,
        page: u64,
        positions: usize,
        ring: usize,
    ) -> io::Result<(Vec<crate::kernels::program::Dispatch>, StateLanding)> {
        // the seat's own record takes the copy: one it holds, or one taken (and mapped) now
        self.ensure_state_pages(&[index])?;
        let layout = self.snapshot_layout(index)?;
        // **The seat has folded nothing until the copy below lands**, said before anything moves.
        // A card of a tensor group that holds every head's state but walks its own (a cut that kept
        // the whole state) clears it first: the card copies its own heads alone, and the rest of
        // the seat's state then holds what a cold prefill's clearing left there — zeros. One card,
        // and a rank that holds its own heads' state alone (TF-P02-099), copy the whole held state
        // and window in one run, so nothing is cleared (a host write the copy would overwrite).
        if layout.states.len() > 1 {
            self.clear_carried_state_of(index)?;
        } else {
            self.runner.wait_behind()?;
            if let Some(held) = self.state_positions.get_mut(index) {
                *held = 0;
            }
        }
        let states = self.working.state_records.va();
        let windows = self.working.state_records.va();
        let mut plan = Vec::with_capacity(layout.states.len() + 1);
        let mut at = 0_u64;
        for run in &layout.states {
            plan.push(copy_dispatch(
                states + run.offset as u64,
                page + at,
                run.bytes,
                plan.is_empty(),
            ));
            at += run.bytes as u64;
        }
        plan.push(copy_dispatch(
            windows + layout.window.offset as u64,
            page + at,
            layout.window.bytes,
            false,
        ));
        // A page that carries the drafter's context, on a card whose drafter has a section: the
        // drafter is told where it stands only once the copy landed.
        // A restore takes the seat a ring (a first followed pass, as NVIDIA's); a dry pool leaves the seat's context
        // unknown until its next sequence.
        let mut dry = false;
        let carried = match self.drafter.as_deref_mut() {
            Some(drafter) if ring > 0 && layout.ring > 0 => {
                match drafter.ring_restore_plan(
                    index,
                    positions,
                    ring,
                    page + layout.ring_offset() as u64,
                )? {
                    Some(copies) => {
                        plan.extend(copies);
                        ring
                    }
                    None => {
                        dry = true;
                        0
                    }
                }
            }
            _ => 0,
        };
        // a ring the restore took is zeroed behind the queue's work ahead of the copies into it
        self.zero_taken_rings()?;
        Ok((
            plan,
            StateLanding {
                index,
                positions,
                carried,
                dry,
            },
        ))
    }

    /// **The seat stands where its restore's copies left it**, once they landed: its state's
    /// positions, its drafter's window, and nothing made ahead for it.
    fn state_landed(&mut self, landing: StateLanding) {
        let StateLanding {
            index,
            positions,
            carried,
            dry,
        } = landing;
        if let Some(held) = self.state_positions.get_mut(index) {
            *held = positions;
        }
        if let Some(drafter) = self.drafter.as_deref_mut() {
            if dry {
                drafter.forget_seat(index);
            } else {
                drafter.ring_restored(index, positions, carried);
            }
        }
        if let Some(slot) = self.prefetched.get_mut(index) {
            *slot = None;
        }
        if let Some(asked) = self.asked.get_mut(index) {
            *asked = (false, false, 0);
        }
        if let Some(selected) = self.selected.get_mut(index) {
            selected.clear();
        }
    }

    /// **Gives `handle`'s page back** as a spare; `true` when this card held it.
    pub fn release_snapshot(&mut self, handle: u64) -> bool {
        self.snapshots.release(handle)
    }

    // ---- prefix transfer images (ABI 28 group 30, ADR-0054) ----------------------------------

    /// **This card's part of a transfer image**: one block's key bytes and value bytes, its
    /// attention layers, and one seat's state and window bytes (its own heads on a rank).
    pub fn transfer_shape(&self) -> io::Result<(usize, usize, usize, usize)> {
        let elements = self
            .geometry
            .block_run_elements(1)
            .map_err(io::Error::other)?;
        Ok((
            self.key_row().bytes(elements),
            self.cache.value_row().bytes(elements),
            self.working.keys.len(),
            self.snapshot_layout(0)?.bytes,
        ))
    }

    /// Every attention layer's key and value cache, in layer order.
    pub(super) fn attention_cache_vas(&self) -> Vec<(u64, u64)> {
        self.working
            .keys
            .iter()
            .zip(&self.working.values)
            .map(|(keys, values)| (keys.va(), values.va()))
            .collect()
    }

    /// **The pieces of the export of a prefix handle's `blocks` and its snapshot page**, and the
    /// part's bytes: every attention layer's key bytes of the blocks, then their value bytes, then
    /// the page, then the shared drafter's window the handle keeps where it keeps one (the part the
    /// header names, `Self::shared_drafter_part`; ADR-0054 amendment of 2026-12-11). A handle whose
    /// page was taken under another layout (a drafter attached or given back since) is not this
    /// layout's state part: a miss.
    fn export_pieces(
        &mut self,
        blocks: &[u32],
        handle: u64,
    ) -> io::Result<(Vec<crate::kernels::transfer::ImagePiece>, usize)> {
        use crate::kernels::transfer::{ImagePiece, block_runs, image_pieces};
        let (key, value, _, state) = self.transfer_shape()?;
        let page = self.snapshots.slot_of(handle).ok_or_else(|| {
            refused(
                io::ErrorKind::NotFound,
                "a transfer of a handle this card holds no snapshot page of",
            )
        })?;
        if self.snapshots.bytes_of(handle) != Some(state) {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                "a snapshot page taken under another page layout",
            ));
        }
        let (mut pieces, kv) = image_pieces(
            &self.attention_cache_vas(),
            &block_runs(blocks),
            (key, value),
        )?;
        pieces.push(ImagePiece {
            image: kv,
            place: tenta_pool_runtime::Loc::Record {
                arena: super::SNAPSHOT_PAGES,
                slot: page,
                offset: 0,
            },
            bytes: state,
        });
        let image = self
            .shared_drafter
            .as_deref_mut()
            .and_then(|drafter| drafter.image_of(handle));
        let Some(image) = image else {
            return Ok((pieces, kv + state));
        };
        let (more, carried) = self.shared_drafter_pieces(&image, kv + state)?;
        pieces.extend(more);
        Ok((pieces, kv + state + carried))
    }

    /// **Begins the export of a prefix handle's `blocks` and its snapshot page through this card's
    /// banks** ([`Self::read_export`]) and answers the part's bytes. The copy engine starts filling
    /// the first two banks at once; nothing the handle holds moves.
    pub fn export_handle(&mut self, blocks: &[u32], handle: u64) -> io::Result<usize> {
        use crate::kernels::transfer::CopyDirection;
        self.end_transfer();
        let (pieces, bytes) = self.export_pieces(blocks, handle)?;
        self.pin_drafter_prefix(handle, true);
        self.banks_export = Some(handle);
        // every plan that wrote what the copies read has finished
        self.runner.finish_pending()?;
        self.runner.wait_behind()?;
        let resolve = self.transfer_resolve();
        self.transfer.begin(
            self.runner.context(),
            (CopyDirection::Out, StreamOf::Prefix),
            &pieces,
            bytes,
            &resolve,
        )?;
        Ok(bytes)
    }

    /// **Enqueues the export of a prefix handle's `blocks` and its snapshot page straight into
    /// `spans`** (ABI 54 group 44, this card's part of the image) under `ticket`, and answers the
    /// part's bytes. The copies read frozen blocks and a held page no word writes, so they run
    /// beside every step; an export through the banks of this card's in progress is forgotten (its
    /// fills read frozen blocks into the banks alone).
    pub(crate) fn enqueue_export(
        &mut self,
        ticket: u64,
        blocks: &[u32],
        handle: u64,
        spans: &[crate::kernels::transfer::HostSpan],
        within: (usize, usize),
    ) -> io::Result<usize> {
        use crate::kernels::transfer::{CopyDirection, clip_pieces, span_copies};
        let started = std::time::Instant::now();
        let (whole, bytes) = self.export_pieces(blocks, handle)?;
        // a window of the image (ABI 55) is this part's range `within` of it
        let pieces = clip_pieces(&whole, within)?;
        let resolve = self.transfer_resolve();
        let copies = span_copies(
            &pieces,
            spans,
            CopyDirection::Out,
            &resolve,
            self.transfer.regions(),
        )?;
        // every plan that wrote what the copies read has finished
        self.runner.finish_pending()?;
        self.runner.wait_behind()?;
        self.transfer.forget_export();
        let context = self.runner.context().clone();
        let touches = crate::kernels::transfer::piece_ranges(&resolve, &pieces)?;
        self.transfer.enqueue_job(
            &context,
            ticket,
            CopyDirection::Out,
            copies,
            touches,
            &resolve,
        )?;
        self.note_export(ticket, "prefix", &pieces, &resolve, started);
        self.pin_drafter_prefix(handle, true);
        self.exporting_prefixes.push((ticket, handle));
        Ok(bytes)
    }

    /// **Copies `into.len()` bytes of the export in progress from `at`**, out of the banks the copy
    /// engine fills; refused when no export is in progress or the range runs past it.
    pub fn read_export(&mut self, at: usize, into: &mut [u8]) -> io::Result<()> {
        // (a seat image's stream through the same banks is no prefix export)
        if self.transfer.direction() != Some(crate::kernels::transfer::CopyDirection::Out)
            || self.transfer.stream_of() != Some(StreamOf::Prefix)
        {
            return Err(io::Error::other("no transfer export is in progress"));
        }
        self.transfer.read(at, into, &self.transfer_resolve())
    }

    /// **How many positions of the drafter's context `handle`'s page carries** on this card, which
    /// a transfer image's header names beside the card's part.
    #[must_use]
    pub fn snapshot_ring(&self, handle: u64) -> usize {
        self.snapshot_layout(0)
            .ok()
            .and_then(|layout| self.snapshots.ring_of(handle, layout.bytes))
            .unwrap_or(0)
    }

    /// **Ends the transfer through the banks in progress on this card**, its copies waited: an
    /// export is forgotten, an import's target with it (the seat it mapped is the caller's to give
    /// back). The banks and the jobs stay.
    pub fn end_transfer(&mut self) {
        self.transfer.end(&self.transfer_resolve());
        self.banks_export_ended();
        if let Some(target) = self.importing.take() {
            self.pin_drafter_seat(target.index, false);
        }
    }

    /// **The blocks `budget` backs over `layers` attention layers of `[key, value]` bytes a block, at
    /// most `whole`** (`tenta_cache::kv_extents::budget_range_blocks`, the range a card test holds a pool to).
    #[cfg(test)]
    pub(crate) fn budget_range_for_a_test(
        budget: u64,
        layers: usize,
        block: [u64; 2],
        whole: usize,
    ) -> usize {
        tenta_cache::kv_extents::budget_range_blocks(budget, layers, block, whole)
    }

    /// **This card's pool as its budget range was cut** (a card test's reading): `(pool blocks,
    /// attention layers, one block's key and value bytes, the id bound's whole blocks)`.
    #[cfg(test)]
    pub(crate) fn pool_range_reading(&self) -> Option<(usize, usize, usize, usize, usize)> {
        let (key, value, layers, _) = self.transfer_shape().ok()?;
        Some((
            self.kv_pool().blocks(),
            layers,
            key,
            value,
            self.geometry.whole_blocks().ok()?,
        ))
    }

    /// **Holds `seat` for an export chain between its windows, or lets it go** (ABI 55): no spill
    /// chooses its blocks while it is held, so a later window reads them where they lie.
    pub(crate) fn hold_seat_for_export(&mut self, seat: usize, held: bool) {
        self.export_holds.retain(|other| *other != seat);
        if held {
            self.export_holds.push(seat);
        }
    }

    /// **Whether a transfer on this card writes or reads `seat`** (an import's seat, through the banks
    /// or by an import chain from its first window to its last one's collect, between windows too; a
    /// seat image's job; an export chain): no spill, fill or relocation chooses its blocks.
    pub(crate) fn transfer_holds_seat(&self, seat: usize) -> bool {
        self.importing
            .as_ref()
            .is_some_and(|target| target.index == seat)
            || self.import_chains.iter().any(|chain| chain.index == seat)
            || self.moving_seats.iter().any(|(_, moving)| *moving == seat)
            || self.export_holds.contains(&seat)
    }

    /// **Pins or unpins `seat`'s drafter ring against reclaim** (a transfer in flight writes or names
    /// the seat's context); nothing on a card without a drafter.
    pub(crate) fn pin_drafter_seat(&mut self, seat: usize, pinned: bool) {
        if let Some(drafter) = self.drafter.as_deref_mut() {
            drafter.pin_ring(seat, pinned);
        }
        // the shared DFlash 2 drafter's context too: no idle let-go takes it while a copy reads or writes it
        if let Some(drafter) = self.shared_drafter.as_deref_mut() {
            drafter.pin_seat(seat, pinned);
        }
    }

    /// **Pins or unpins a published prefix's shared drafter part** while an export of its image reads it (the review of
    /// `cf7e23048`, its M3): no seat's mapping, ring or room road takes its blocks or window meanwhile, and a drop asked
    /// meanwhile is done at the unpin. Nothing on a card without the shared drafter.
    fn pin_drafter_prefix(&mut self, handle: u64, pinned: bool) {
        if let Some(drafter) = self.shared_drafter.as_deref_mut() {
            drafter.pin_prefix(handle, pinned);
        }
    }

    /// **Ends an export through the banks in progress on this card**, and nothing else.
    pub fn end_export(&mut self) {
        if self.transfer.direction() == Some(crate::kernels::transfer::CopyDirection::Out) {
            self.transfer.end(&self.transfer_resolve());
        }
        self.banks_export_ended();
    }

    /// The export through the banks ended: its prefix's drafter part unpinned.
    fn banks_export_ended(&mut self) {
        if let Some(handle) = self.banks_export.take() {
            self.pin_drafter_prefix(handle, false);
        }
    }

    /// **This card's transfer staging**: its copy queue's jobs, polled, cancelled and retired by
    /// the model's group 44 words.
    pub(crate) fn card_transfer(&mut self) -> &mut crate::kernels::transfer::CardTransfer {
        &mut self.transfer
    }

    /// **Where this card's transfer copies lie now**: every attention layer's key arena, then every
    /// value arena, at one block's bytes of the cache's geometry (a pool cut at its size has no
    /// extents to read it from; under the one byte budget the pool's arenas answer the same bytes a
    /// block), card and store ids alike; and the records arenas a transfer names: the state records
    /// ([`super::STATE_RECORDS`], a seat's state and window in its slot), the snapshot pages held
    /// ([`super::SNAPSHOT_PAGES`], by their slots) and a DFlash drafter's rings
    /// ([`super::DRAFTER_RINGS`] on, a ring the record of its region). Built at each call that feeds
    /// or drains the card's jobs and never kept, so a job's places are resolved where the engine
    /// holds them at submit.
    pub(crate) fn transfer_resolve(&self) -> super::AmdResolve {
        use super::RecordArena;
        let (key, value) = self
            .geometry
            .block_run_elements(1)
            .map_or((0, 0), |elements| {
                (
                    self.key_row().bytes(elements),
                    self.cache.value_row().bytes(elements),
                )
            });
        let mut resolve =
            crate::kernels::transfer::image_resolve(&self.attention_cache_vas(), (key, value))
                .0
                .with_deep(self.transfer.deep_geometry())
                .with_records(
                    super::STATE_RECORDS,
                    RecordArena::Strided {
                        base: self.working.state_records.va(),
                        stride: self.record_layout.stride(),
                        slots: self.record_layout.slots() as u64,
                    },
                )
                .with_records(
                    super::SNAPSHOT_PAGES,
                    RecordArena::Pages(self.snapshots.pages()),
                );
        let rings = self
            .drafter
            .as_deref()
            .map(crate::kernels::drafter::Drafter::ring_arenas)
            .unwrap_or_default();
        for (index, (base, stride, slots)) in rings.into_iter().enumerate() {
            let Some(arena) = u32::try_from(index)
                .ok()
                .and_then(|index| super::DRAFTER_RINGS.0.checked_add(index))
            else {
                break;
            };
            resolve = resolve.with_records(
                tenta_pool_runtime::ArenaId(arena),
                RecordArena::Strided {
                    base,
                    stride,
                    slots,
                },
            );
        }
        // (the shared DFlash 2 drafter's image arenas take the same ids: the two drafters never attach together)
        for (arena, records) in self.shared_drafter_records() {
            resolve = resolve.with_records(arena, records);
        }
        resolve
    }

    /// **Moves this card's jobs on without waiting** ([`crate::kernels::transfer::CardTransfer::advance`]
    /// over [`Self::transfer_resolve`]), nothing noted: a second model's word moving this one's work
    /// on. A card with no copy queue has nothing to move, and no resolve is built for it.
    pub(crate) fn advance_card_jobs(&mut self) {
        if !self.transfer.has_queue() {
            return;
        }
        let resolve = self.transfer_resolve();
        self.transfer.advance(&resolve);
    }

    /// **Makes this card's copy queue if it has none**, and no bank: what an import as a job of
    /// the queue goes through (ABI 54 group 44), asked of every card before any card maps.
    pub fn prepare_transfer_queue(&mut self) -> io::Result<()> {
        let context = self.runner.context().clone();
        self.transfer.prepare_queue(&context)
    }

    /// **Enqueues a job of `pieces` straight between this card and `spans`** under `ticket`, after
    /// every plan on the compute queue has finished (a seat image's part, ABI 54 group 44: its
    /// blocks and state record, which the seat's pending move keeps every word from touching).
    pub(crate) fn enqueue_pieces(
        &mut self,
        ticket: u64,
        seat: usize,
        pieces: &[crate::kernels::transfer::ImagePiece],
        spans: &[crate::kernels::transfer::HostSpan],
        direction: crate::kernels::transfer::CopyDirection,
    ) -> io::Result<()> {
        let started = std::time::Instant::now();
        let resolve = self.transfer_resolve();
        let copies = crate::kernels::transfer::span_copies(
            pieces,
            spans,
            direction,
            &resolve,
            self.transfer.regions(),
        )?;
        self.runner.finish_pending()?;
        self.runner.wait_behind()?;
        let context = self.runner.context().clone();
        let touches = crate::kernels::transfer::piece_ranges(&resolve, pieces)?;
        self.transfer
            .enqueue_job(&context, ticket, direction, copies, touches, &resolve)?;
        if direction == crate::kernels::transfer::CopyDirection::Out {
            self.note_export(ticket, "seat", pieces, &resolve, started);
        }
        self.moving_seats.push((ticket, seat));
        self.pin_drafter_seat(seat, true);
        Ok(())
    }

    /// The job `ticket` no longer reads a prefix it exports: the prefix's drafter part unpinned.
    fn prefix_export_ended(&mut self, ticket: u64) {
        while let Some(at) = self
            .exporting_prefixes
            .iter()
            .position(|(job, _)| *job == ticket)
        {
            let (_, handle) = self.exporting_prefixes.remove(at);
            self.pin_drafter_prefix(handle, false);
        }
    }

    /// The seat-image job `ticket` no longer moves its seat: its ring unpinned.
    fn seat_move_ended(&mut self, ticket: u64) {
        if let Some(at) = self.moving_seats.iter().position(|(job, _)| *job == ticket) {
            let (_, seat) = self.moving_seats.remove(at);
            self.pin_drafter_seat(seat, false);
        }
    }

    /// The card a region of this engine's model is registered on.
    pub(crate) fn transfer_context(&self) -> crate::submit::NativeContext {
        self.runner.context().clone()
    }

    /// **Ends the job `ticket` on this card now**: no more of it fed, every copy in flight waited, the
    /// job forgotten. An import chain it is a window of stands ([`Self::drop_import_chain`] ends it); the
    /// seat it mapped is the caller's to give back.
    pub fn abandon_import(&mut self, ticket: u64) {
        let resolve = self.transfer_resolve();
        self.transfer.abandon_job(ticket, &resolve);
        self.seat_move_ended(ticket);
        self.prefix_export_ended(ticket);
    }

    /// **The bytes the pool lacks for `seat` to take an image of `positions` now**, `None` where it
    /// has the room: the room condition of [`Self::admit_import`] alone, asked before an
    /// asynchronous import begins, so a pool that cannot give is a retryable refusal rather than a
    /// miss (ABI 54), its blocks short at the one byte budget's bytes for them or, for a pool cut at
    /// its size, the pool's bytes a block.
    ///
    /// **On a pool with no host store the room counts the extents the budget can still back** past
    /// the promised seats' records ([`Self::backable_blocks_past_records`], what the import's own
    /// backing, [`Self::prepare_import_room`], then maps): the image's window zero backs every
    /// extent it needs or, where a card's budget cannot back them all, none, and answers the bytes
    /// short for the host's room road. A pool with a store is answered as before (its `room_for`
    /// counts the store's free slots). Without it a pool with no host store answered a room miss for
    /// any image past its backed free blocks, whatever its budget still held (2026-11-21,
    /// `evidence/TF-P02-104/amd-storeless-import-backing-20261121.md`: a 128-block image refused
    /// `bytes_short=134217728` beside 12 GB of the budget free).
    #[must_use]
    pub fn import_bytes_short(
        &self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
    ) -> Option<u64> {
        let blocks = positions / self.geometry.block_positions().max(1);
        let room = self
            .pool
            .table
            .room_for(seat.index())
            .unwrap_or(0)
            .saturating_add(if self.pool.table.has_store() {
                0
            } else {
                self.backable_blocks_past_records(true)
            });
        let short = blocks.checked_sub(room).filter(|short| *short > 0)?;
        let pool = self.kv_pool();
        Some(self.one_budget_bytes_for_blocks(short).unwrap_or_else(|| {
            (pool.bytes() / (pool.blocks().max(1) as u64)).saturating_mul(short as u64)
        }))
    }

    /// **Whether `seat` may take an image part of `positions` now**, asked before any card moves:
    /// the seat holds nothing on this card, no verify waits, the positions are whole blocks on the
    /// snapshot grid, this card's part is `(kv, state)` bytes, the pool has the blocks, and the
    /// `ring` drafter positions the part carries fit the page's drafter section (none without one).
    pub fn admit_import(
        &self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        (kv, state, ring): (usize, usize, usize),
    ) -> io::Result<()> {
        use crate::kernels::transfer::kv_image_bytes;
        let index = seat.index();
        let block = self.geometry.block_positions();
        let grid = self.snapshot_grid();
        let (key, value, layers, page) = self.transfer_shape()?;
        let blocks = positions / block.max(1);
        let room = self.pool.table.room_for(index).unwrap_or(0);
        let section = self.snapshot_layout(0)?.ring;
        // (a part past the page is a shared drafter's of the image's positions, adopted or passed over at the map)
        let carried = state.saturating_sub(page);
        let ring_fits = if carried > 0 {
            section == 0 && ring == positions
        } else {
            ring == 0
                || (section > 0
                    && ring <= crate::kernels::dflash::RING_SNAPSHOT_POSITIONS
                    && ring <= positions)
        };
        if index >= self.seats()
            || !ring_fits
            || positions == 0
            || grid == 0
            || !positions.is_multiple_of(block)
            || !positions.is_multiple_of(grid)
            || self.pool.table.held(index).unwrap_or(0) != 0
            || self.pending.get(index).is_some_and(Option::is_some)
            || !self.pool.table.shares()
            // an imported text prefix under image runs set ahead would turn them wrongly
            || !self.rope_is_plain(index)
            || state < page
            || kv_image_bytes(layers, blocks, (key, value))? != kv
            || room < blocks
        {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                format!(
                    "seat {index} cannot take an image of {positions} positions: it must hold \
                     nothing, on the {grid}-position grid, with the pool's room and this card's \
                     layout"
                ),
            ));
        }
        Ok(())
    }

    /// **Makes what an import goes through on this card**, moving nothing: the card's queue and
    /// banks. Asked of every card before any card maps (`transfer_image::import_across`), so a
    /// queue or pages the system refuses are a miss with nothing moved.
    pub fn prepare_import(&mut self) -> io::Result<()> {
        let context = self.runner.context().clone();
        self.transfer.prepare(&context)
    }

    /// **Maps the empty `seat`'s first `positions` positions for an image part of `kv` key/value
    /// bytes then `state` bytes and answers the part's pieces, the blocks mapped and what the seat
    /// stands at once they land**: the blocks are mapped from the pool, row first, before any byte
    /// moves; every attention layer's key and value bytes land in them, and the state part straight
    /// in the seat's own state record and window (and the drafter's ring), cleared first where the
    /// part does not cover them, so an import holds no snapshot page and runs nothing on the compute
    /// queue past the clearing. A failure leaves the caller to give the seat back.
    ///
    /// **A pool with a host store places an image past the card's room, nothing spilled** (the memory
    /// plan's section 3.6b): the card share is the model's split, made before any card maps
    /// ([`Self::import_card_blocks`]: the room backed, at least the keep tail); the leading blocks past
    /// it are placed straight in store slots ([`Self::place_import_lead`]) and the tail mapped on the
    /// card, so the seat stands as one that prefilled the prompt would: its oldest blocks in the
    /// store, its newest on the card. The copies then write every block where it lies, the store's
    /// blocks in host memory at their ids in their arenas' range, so every byte is the image's.
    fn map_import_pieces(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        (kv, state, ring): (usize, usize, usize),
    ) -> io::Result<(
        Vec<crate::kernels::transfer::ImagePiece>,
        ImportTarget,
        String,
    )> {
        use crate::kernels::transfer::{block_runs, image_pieces};
        let started = std::time::Instant::now();
        self.admit_import(seat, positions, (kv, state, ring))?;
        let index = seat.index();
        let (key, value, _, _) = self.transfer_shape()?;
        let block = self.geometry.block_positions().max(1);
        let total = positions / block;
        // **the phases a map spends** (`import_map` on stderr, one line an import a card): the
        // room (extents backed, blocks spilled), the rows, the state's plan and the queue's wait
        let (backing, spilling, spilled, extents) = (
            self.pool.kv_use.backing,
            self.pool.kv_use.spilling,
            self.pool.kv_use.spilled,
            self.pool.extents.map_or(0, |extents| extents.backed),
        );
        let (mut room, mut parts) = (std::time::Duration::ZERO, 0_usize);
        // **an image past the card's room is placed, never spilled** (under a host store): its
        // leading blocks go straight into store slots the copies write in place, its tail onto the
        // card's blocks (at least the keep tail), as a spill would leave it, so no block is mapped
        // twice and no other seat's block moves; a split the card and the store cannot give now is
        // refused before anything is taken, `bytes_short` named
        let at = std::time::Instant::now();
        let card = self.import_card_blocks(index, total)?;
        let lead = total - card;
        self.place_import_lead(index, lead)?;
        room += at.elapsed();
        if lead > 0 {
            parts += 1;
        }
        if lead < total {
            let mapped = self
                .pool
                .table
                .map_and_row(index, total * block)
                .map_err(io::Error::other)?;
            if mapped.region() != index {
                return Err(io::Error::other(format!(
                    "an import into seat {index} was handed a row mapped for region {}",
                    mapped.region()
                )));
            }
            if let Some(row) = mapped.to_send() {
                self.block_table.write(mapped.at(), row)?;
            }
            self.send_append_row()?;
            parts += 1;
        }
        // the seat's blocks now: the lead names store slots, the tail card blocks
        let blocks = self
            .pool
            .table
            .region_blocks(index, total)
            .map_err(io::Error::other)?;
        let (mut pieces, bytes) = image_pieces(
            &self.attention_cache_vas(),
            &block_runs(&blocks),
            (key, value),
        )?;
        if bytes != kv {
            return Err(io::Error::other(format!(
                "a transfer plan addresses {bytes} host bytes of an image part of {kv}"
            )));
        }
        // the state part lands where the restore of a page at offset zero would copy it; a ring the
        // restore took is pinned against reclaim until the import ends (the seat takes no word, so
        // it goes idle while the copies still write the ring)
        let mapped = started.elapsed();
        let page = self.transfer_shape()?.3;
        let carried = state.saturating_sub(page);
        let page_ring = if carried > 0 { 0 } else { ring };
        let (plan, landing) = self.state_restore_plan(index, 0, positions, page_ring)?;
        self.pin_drafter_seat(index, true);
        let state_pieces = restore_pieces(&plan, 0, kv, &self.transfer_resolve())?;
        if state_pieces
            .last()
            .is_some_and(|piece| piece.image + piece.bytes > kv + page)
        {
            return Err(io::Error::other(
                "a restore plan reaches past the image part's state",
            ));
        }
        pieces.extend(state_pieces);
        // **the shared drafter's part past the page** (ADR-0054 amendment of 2026-12-11): adopted where it is this
        // drafter's part of the positions, its bytes landing in the seat's context, so the seat drafts at once; passed over
        // (named by no piece) otherwise, the seat drafting once it has written a window
        let mut adopted = false;
        if let Some(image) = self.shared_drafter_adopt(index, positions, carried) {
            match self.shared_drafter_pieces(&image, kv + page) {
                Ok((more, _)) => {
                    pieces.extend(more);
                    adopted = true;
                }
                Err(error) => {
                    self.shared_drafter_release(index);
                    eprintln!("tenta-backend-amd shared_drafter_image_refused {error}");
                }
            }
        }
        // every plan before the copies (the spills, the rows, the clearing) has finished
        let restored = started.elapsed();
        self.runner.finish_pending()?;
        self.runner.wait_behind()?;
        let ms = |duration: std::time::Duration| duration.as_secs_f64() * 1e3;
        let phases = format!(
            "tenta-backend-amd import_map seat={index} blocks={total} stored={lead} parts={parts} \
             room_ms={:.1} backing_ms={:.1} extents={} spilling_ms={:.1} spilled={} \
             rows_ms={:.1} restore_ms={:.1} wait_ms={:.1} drafter_part={carried} drafter_adopted={adopted}",
            ms(room),
            ms(self.pool.kv_use.backing.saturating_sub(backing)),
            self.pool
                .extents
                .map_or(0, |extents| extents.backed)
                .saturating_sub(extents),
            ms(self.pool.kv_use.spilling.saturating_sub(spilling)),
            self.pool.kv_use.spilled - spilled,
            ms(mapped.saturating_sub(room)),
            ms(restored.saturating_sub(mapped)),
            ms(started.elapsed().saturating_sub(restored)),
        );
        Ok((
            pieces,
            ImportTarget {
                index,
                blocks,
                landing,
            },
            phases,
        ))
    }

    /// **Maps the empty `seat` for an image part and begins its import through this card's banks**
    /// ([`Self::write_import`], then [`Self::settle_import`]) and answers the physical blocks mapped
    /// ([`Self::map_import_pieces`]). A failure leaves the caller to give the seat back.
    pub fn map_import(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        (kv, state, ring): (usize, usize, usize),
    ) -> io::Result<Vec<u32>> {
        use crate::kernels::transfer::CopyDirection;
        // (a seat whose blocks or record move gives up the prompt pass a cut left on it, ABI 80)
        self.drop_cut_of(seat.index());
        self.end_transfer();
        let (pieces, target, phases) =
            self.map_import_pieces(seat, positions, (kv, state, ring))?;
        eprintln!("{phases}");
        let blocks = target.blocks.clone();
        self.importing = Some(target);
        let context = self.runner.context().clone();
        let resolve = self.transfer_resolve();
        self.transfer.begin(
            &context,
            (CopyDirection::In, StreamOf::Prefix),
            &pieces,
            kv + state,
            &resolve,
        )?;
        Ok(blocks)
    }

    /// **Maps the empty `seat` for an image part and opens its import chain** (ABI 54 group 44, in
    /// windows since ABI 60): the seat's blocks and state record taken and its part's pieces planned
    /// ([`Self::map_import_pieces`]), every plan before the copies finished, and the chain held until
    /// its last window lands ([`Self::land_import_chain`]) or it is ended ([`Self::drop_import_chain`]).
    /// Each window is enqueued by [`Self::enqueue_import_window`]; no word reads or moves the seat's
    /// blocks or state meanwhile, so the copies run beside every other seat's steps. Answers the
    /// physical blocks mapped. A failure leaves the caller to give the seat back.
    pub(crate) fn open_prefix_import_chain(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        (kv, state, ring): (usize, usize, usize),
    ) -> io::Result<Vec<u32>> {
        #[cfg(test)]
        if crate::kernels::transfer::import_map_failure_for_tests::fails_now() {
            return Err(io::Error::other(
                "an injected refusal of this card's import map",
            ));
        }
        let (pieces, target, phases) =
            self.map_import_pieces(seat, positions, (kv, state, ring))?;
        eprintln!("{phases}");
        let ImportTarget {
            index,
            blocks,
            landing,
        } = target;
        self.import_chains.retain(|chain| chain.index != index);
        self.import_chains.push(ImportChainCard {
            index,
            pieces,
            blocks: blocks.clone(),
            landing: Some(landing),
        });
        Ok(blocks)
    }

    /// **Opens the import chain of a seat image's part** (ABI 54 group 44, in windows since ABI 60):
    /// `part`, which [`Self::take_seat_image`] took for `seat`, is what its windows write, after every
    /// plan on the compute queue has finished (the take's rows and clearing); the seat's drafter ring
    /// is pinned until the chain lands or ends.
    pub(crate) fn open_seat_import_chain(
        &mut self,
        seat: usize,
        part: &super::seat_image::SeatPart,
    ) -> io::Result<()> {
        self.runner.finish_pending()?;
        self.runner.wait_behind()?;
        let pieces = part
            .segments
            .iter()
            .map(
                |(offset, place, bytes)| crate::kernels::transfer::ImagePiece {
                    image: *offset as usize,
                    place: *place,
                    bytes: *bytes as usize,
                },
            )
            .collect();
        self.import_chains.retain(|chain| chain.index != seat);
        self.import_chains.push(ImportChainCard {
            index: seat,
            pieces,
            blocks: part.blocks.clone(),
            landing: None,
        });
        self.pin_drafter_seat(seat, true);
        Ok(())
    }

    /// **Enqueues one window of `seat`'s import chain straight from `spans`** under `ticket`: the
    /// part's range `within` of the pieces planned at the chain's first window, after checking the seat
    /// still maps the blocks they name (a chain holds them, so a mismatch is a broken hold, refused
    /// with nothing enqueued). Copies of one card run in submission order, so a chain's windows land in
    /// order on its queue.
    pub(crate) fn enqueue_import_window(
        &mut self,
        ticket: u64,
        seat: usize,
        spans: &[crate::kernels::transfer::HostSpan],
        within: (usize, usize),
    ) -> io::Result<()> {
        use crate::kernels::transfer::{CopyDirection, clip_pieces, piece_ranges, span_copies};
        let started = std::time::Instant::now();
        let chain = self
            .import_chains
            .iter()
            .find(|chain| chain.index == seat)
            .ok_or_else(|| io::Error::other("an import window of a seat no chain holds"))?;
        let now = self
            .pool
            .table
            .region_blocks(seat, chain.blocks.len())
            .map_err(io::Error::other)?;
        if now != chain.blocks {
            return Err(io::Error::other(
                "the importing seat's blocks moved between two windows",
            ));
        }
        let pieces = clip_pieces(&chain.pieces, within)?;
        let resolve = self.transfer_resolve();
        let copies = span_copies(
            &pieces,
            spans,
            CopyDirection::In,
            &resolve,
            self.transfer.regions(),
        )?;
        let context = self.runner.context().clone();
        self.transfer.enqueue_job(
            &context,
            ticket,
            CopyDirection::In,
            copies,
            piece_ranges(&resolve, &pieces)?,
            &resolve,
        )?;
        eprintln!(
            "tenta-backend-amd import_window seat={seat} ticket={ticket} from={} bytes={} \
             enqueue_ms={:.1}",
            within.0,
            within.1 - within.0,
            started.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }

    /// **`seat`'s import chain lands** (its last window collected done): the chain ends, the drafter
    /// ring is unpinned, and a prefix image's seat stands where its state part put it (its positions,
    /// its drafter's window). `false` for a seat no chain holds on this card.
    pub(crate) fn land_import_chain(&mut self, seat: usize) -> bool {
        let Some(at) = self
            .import_chains
            .iter()
            .position(|chain| chain.index == seat)
        else {
            return false;
        };
        let chain = self.import_chains.remove(at);
        self.pin_drafter_seat(seat, false);
        if let Some(landing) = chain.landing {
            self.state_landed(landing);
        }
        true
    }

    /// **`seat`'s import chain ends unlanded** (a cancel, a failed window, a release, retire or
    /// truncate between windows): the chain forgotten and the drafter ring unpinned; the seat it
    /// mapped is the caller's to give back, every copy of its windows waited first.
    pub(crate) fn drop_import_chain(&mut self, seat: usize) {
        if let Some(at) = self
            .import_chains
            .iter()
            .position(|chain| chain.index == seat)
        {
            self.import_chains.remove(at);
            self.pin_drafter_seat(seat, false);
        }
    }

    /// **The blocks every import chain on this card holds**: no relocation moves them
    /// (`SeatPool::relocate_from`, through [`Self::relocate_kv`] and the room roads).
    pub(crate) fn import_chain_blocks(&self) -> std::collections::BTreeSet<u32> {
        self.import_chains
            .iter()
            .flat_map(|chain| chain.blocks.iter().copied())
            .collect()
    }

    /// **The blocks `seat` maps now, in its own order, and the blocks the pool's rows and handles
    /// hold** (a card test's reading of where an import chain's seat lies between windows).
    #[cfg(test)]
    pub(crate) fn seat_blocks_for_a_test(&self, seat: usize) -> io::Result<(Vec<u32>, usize)> {
        let held = self.pool.table.held(seat).map_err(io::Error::other)?;
        let blocks = self
            .pool
            .table
            .region_blocks(seat, held)
            .map_err(io::Error::other)?;
        Ok((blocks, self.pool.table.blocks_in_use()))
    }

    /// **Retires `ticket`'s job once nothing of it is in flight** and answers its last progress
    /// (kept, `Pending`, while copies are in flight; `None` for no such job). An import window's seat
    /// stands where it is: its chain lands, or is ended, at the model's word.
    pub(crate) fn retire_transfer_job(
        &mut self,
        ticket: u64,
    ) -> Option<crate::kernels::transfer::JobProgress> {
        use crate::kernels::transfer::JobState;
        self.note_exports_done();
        let resolve = self.transfer_resolve();
        let progress = self.transfer.retire_job(ticket, &resolve)?;
        if progress.state == JobState::Pending {
            return Some(progress);
        }
        self.export_collected(ticket, progress.state);
        self.seat_move_ended(ticket);
        self.prefix_export_ended(ticket);
        Some(progress)
    }

    /// **Writes `bytes` of the import in progress at `at`** of this card's part, in order, after
    /// checking the seat still maps the blocks its copies were planned on (a word between two
    /// windows that moved them ends the import).
    pub fn write_import(&mut self, at: usize, bytes: &[u8]) -> io::Result<()> {
        self.admit_import_target()?;
        // (a seat image's stream through the same banks is no prefix import)
        if self.transfer.stream_of() != Some(StreamOf::Prefix) {
            return Err(io::Error::other("no transfer import is in progress"));
        }
        self.transfer.write(at, bytes, &self.transfer_resolve())
    }

    /// **Completes the import in progress into `seat`**: its last copies waited, so the seat stands
    /// at the image's positions as after an attach (its blocks its own, not frozen), its state and
    /// the drafter's carried positions where the part put them. A failure leaves the caller to
    /// give the seat back.
    pub fn settle_import(&mut self, seat: crate::kernels::chunk::Seat) -> io::Result<()> {
        // (a seat whose blocks or record move gives up the prompt pass a cut left on it, ABI 80)
        self.drop_cut_of(seat.index());
        let admitted = self
            .admit_import_target()
            .and_then(|()| match &self.importing {
                Some(target) if target.index == seat.index() => Ok(()),
                _ => Err(io::Error::other("an import settled into another seat")),
            });
        // the copies in flight are waited (or the queue given up) before the seat is named landed
        let finished = match admitted {
            Ok(()) => self.transfer.finish(&self.transfer_resolve()),
            Err(error) => {
                self.transfer.end(&self.transfer_resolve());
                Err(error)
            }
        };
        let Some(target) = self.importing.take() else {
            return Err(io::Error::other("no import is in progress on this card"));
        };
        self.pin_drafter_seat(target.index, false);
        finished.map(|()| self.state_landed(target.landing))
    }

    /// The import in progress, its seat still mapping exactly the blocks its copies were planned
    /// on.
    fn admit_import_target(&self) -> io::Result<()> {
        let target = self
            .importing
            .as_ref()
            .ok_or_else(|| io::Error::other("no import is in progress on this card"))?;
        let now = self
            .pool
            .table
            .region_blocks(target.index, target.blocks.len())
            .map_err(io::Error::other)?;
        if now != target.blocks {
            return Err(io::Error::other(
                "the importing seat's blocks moved between two windows",
            ));
        }
        Ok(())
    }

    /// **The image part the export of `blocks` and `handle`'s page writes, read by the copy
    /// program into a host buffer** (the export before the banks): the card tests' reference that
    /// the banks' image is the same bytes.
    #[cfg(test)]
    pub fn reference_export_part(&mut self, blocks: &[u32], handle: u64) -> io::Result<Vec<u8>> {
        use crate::kernels::transfer::{
            ImagePiece, block_runs, image_pieces, reference_export_plan, submit_in_parts,
        };
        let (key, value, _, state) = self.transfer_shape()?;
        let page = self
            .snapshots
            .slot_of(handle)
            .ok_or_else(|| io::Error::other("no page"))?;
        let (mut pieces, kv) = image_pieces(
            &self.attention_cache_vas(),
            &block_runs(blocks),
            (key, value),
        )?;
        pieces.push(ImagePiece {
            image: kv,
            place: tenta_pool_runtime::Loc::Record {
                arena: super::SNAPSHOT_PAGES,
                slot: page,
                offset: 0,
            },
            bytes: state,
        });
        let buffer = MemoryBuffer::allocate(
            self.runner.context(),
            (kv + state) as u64,
            MemoryKind::HostData,
        )?;
        let plan = reference_export_plan(&pieces, buffer.va(), &self.transfer_resolve())?;
        submit_in_parts(&plan, |part| self.runner.submit(part).map(|_| ()))?;
        let mut bytes = vec![0_u8; kv + state];
        buffer.read(0, &mut bytes)?;
        Ok(bytes)
    }

    /// **Releases spare pages until at most `keep` remain**, a written one zeroed first: what a budget that
    /// shrank, a store switched off, or a publication that missed after staging leaves.
    pub fn trim_spare_pages(&mut self, keep: usize) {
        self.snapshots.trim(keep);
    }
}

/// **What a restore checks of the page, after the seat already maps the handle's blocks.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RestoreState {
    pub(crate) page_positions: Option<usize>,
    pub(crate) positions: usize,
    pub(crate) index: usize,
    pub(crate) seats: usize,
    /// The blocks the seat maps now: the handle's, since the attach adopted them first.
    pub(crate) held_blocks: usize,
}

/// **Whether a page may be restored**: held at exactly these positions, for a seat this engine
/// holds. **Not whether the seat is empty** — it is not by then: the attach maps the handle's
/// blocks first, and the empty-seat check (`admit_restore`) is made on every card before anything
/// moves. Asking it again here was the first card run's defect: the second request's attach
/// refused itself after its blocks were mapped and crossed as a lost device.
pub(crate) const fn page_restorable(state: &RestoreState) -> bool {
    matches!(state.page_positions, Some(at) if at == state.positions) && state.index < state.seats
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// **A restore plan's copies become pieces that name records** (ADR-0069 step 3, commit 2b): each
    /// flat copy out of the page lies at its page offset past the key/value part and names the record
    /// its destination lies in, which resolves to the destination again, in image order; a copy that
    /// lands in no record the card resolves is refused, never laid at an address.
    ///
    /// **Mutation.** Lay a piece at its destination's offset from the records' base, or keep the plan's
    /// order: this fails.
    #[test]
    fn a_restore_plans_copies_name_the_records_they_land_in() {
        use crate::kernels::schedule::{DRAFTER_RINGS, RecordArena, STATE_RECORDS};
        let resolve = super::super::AmdResolve::default()
            .with_records(
                STATE_RECORDS,
                RecordArena::Strided {
                    base: 0x10_0000,
                    stride: 0x4000,
                    slots: 8,
                },
            )
            .with_records(
                DRAFTER_RINGS,
                RecordArena::Strided {
                    base: 0x90_0000,
                    stride: 0x2000,
                    slots: 4,
                },
            );
        let page = 0x5000_0000;
        let plan = [
            copy_dispatch(0x90_2000 + 64, page + 0x4000, 8192, false),
            copy_dispatch(0x10_8000 + 32, page, 16_384, true),
        ];
        let pieces = restore_pieces(&plan, page, 1 << 20, &resolve).unwrap();
        assert_eq!(
            pieces
                .iter()
                .map(|piece| (piece.image, piece.place, piece.bytes))
                .collect::<Vec<_>>(),
            vec![
                (
                    1 << 20,
                    tenta_pool_runtime::Loc::Record {
                        arena: STATE_RECORDS,
                        slot: 2,
                        offset: 32
                    },
                    16_384
                ),
                (
                    (1 << 20) + 0x4000,
                    tenta_pool_runtime::Loc::Record {
                        arena: DRAFTER_RINGS,
                        slot: 1,
                        offset: 64
                    },
                    8192
                ),
            ]
        );
        use tenta_pool_runtime::Resolve;
        assert_eq!(
            resolve.resolve(pieces[0].place),
            Some(tenta_pool_runtime::DeviceAddr(0x10_8020))
        );
        let astray = [copy_dispatch(0x30_0000, page, 8192, false)];
        assert!(restore_pieces(&astray, page, 0, &resolve).is_err());
    }

    /// **A held page keeps the lowest slot no other held page has** until it is given back, and the
    /// pages a transfer's resolve reads are the held ones by slot.
    #[test]
    fn a_held_page_keeps_the_lowest_free_slot() {
        let zeroed = std::rc::Rc::new(std::cell::Cell::new(0));
        let page = |size| Counting {
            size,
            zeroed: std::rc::Rc::clone(&zeroed),
        };
        let mut store = SnapshotPages::<Counting>::default();
        store.hold(10, page(64), 16, 0, 64);
        store.hold(11, page(128), 16, 0, 128);
        store.hold(12, page(64), 32, 0, 64);
        assert_eq!(
            [10, 11, 12].map(|handle| store.slot_of(handle)),
            [Some(0), Some(1), Some(2)]
        );
        assert!(store.release(11));
        store.hold(13, page(256), 48, 0, 256);
        assert_eq!(store.slot_of(13), Some(1), "the slot given back");
        assert_eq!(store.slot_of(12), Some(2), "a held page keeps its slot");
        assert_eq!(
            store.pages(),
            [(0, (0x1000, 64)), (1, (0x1000, 256)), (2, (0x1000, 64))].into()
        );
    }

    /// Qwen 3.8 27B's recurrence: 48 recurrent layers, 48 value heads of 128 x 128, a window of
    /// three positions of 10,240 channels.
    fn qwen(slot: usize, owned: Option<(usize, usize)>) -> PageShape {
        PageShape {
            slot,
            recurrent_layers: 48,
            state_span: 48 * 128 * 128,
            head_elements: 128 * 128,
            window_span: 3 * 10_240,
            history: 0,
            owned,
            ring: 0,
            record_align: 0,
        }
    }

    /// **A one-card page is the seat's whole state and window**: 144 MiB and 5.625 MiB, one run
    /// each, at the seat's own slot.
    #[test]
    fn a_one_card_page_is_the_whole_state_and_window() {
        let layout = page_layout(qwen(3, None)).unwrap();
        // a record a slot: every layer's state, every layer's window, a tail page
        let record = 150_994_944 + 5_898_240 + 4_096;
        assert_eq!(layout.states.len(), 1);
        assert_eq!(layout.states[0].bytes, 48 * 48 * 128 * 128 * 4);
        assert_eq!(layout.states[0].offset, 3 * record);
        assert_eq!(layout.window.bytes, 48 * 3 * 10_240 * 4);
        assert_eq!(layout.window.offset, 3 * record + 150_994_944);
        assert_eq!(layout.bytes, 150_994_944 + 5_898_240);
    }

    /// **A rank's page is its own heads of every layer**, a run a layer, and the whole window.
    ///
    /// **Mutation.** Drop `first`'s offset or copy every head: a row moves.
    #[test]
    fn a_rank_page_is_its_own_heads_of_every_layer() {
        let layout = page_layout(qwen(1, Some((24, 24)))).unwrap();
        assert_eq!(layout.states.len(), 48);
        let layer = 48 * 128 * 128 * 4;
        let seat = 48 * layer + 48 * 3 * 10_240 * 4 + 4_096;
        assert_eq!(layout.states[0].offset, seat + 24 * 128 * 128 * 4);
        assert_eq!(layout.states[1].offset, seat + layer + 24 * 128 * 128 * 4);
        assert!(
            layout
                .states
                .iter()
                .all(|run| run.bytes == 24 * 128 * 128 * 4)
        );
        assert_eq!(layout.bytes, 48 * 24 * 128 * 128 * 4 + 48 * 3 * 10_240 * 4);
    }

    /// **A rank that holds its own heads' state alone pages the same bytes** (TF-P02-099): the
    /// compact buffer's page is one run per seat, and copying it out of a compact state gives the
    /// bytes, in the same order, that a run a layer gave out of a state of every head — so pages,
    /// swap images and transfer images of the two layouts are one another's. Checked over every
    /// seat and both halves of the shadow ping-pong, against buffers filled with each element's
    /// own (seat, layer, head, element) identity.
    ///
    /// **Mutation.** Keep the per-layer runs over the compact buffer, or read a compact seat at the
    /// whole state's stride: a byte moves.
    #[test]
    fn a_compact_rank_page_holds_the_bytes_the_whole_state_paged() {
        let (layers, heads, element) = (3_usize, 4_usize, COPY_GRANULE / 4);
        let (first, owned) = (2_usize, 2_usize);
        let seats = 3_usize;
        // the slot of an element of the whole state, and of the compact one
        let mark = |slot: usize, layer: usize, head: usize, at: usize| {
            u32::try_from(((slot * 16 + layer) * 16 + head) * element + at + 1).unwrap()
        };
        // the records of every slot as the engine lays them out, each element its own identity
        let records = |held: std::ops::Range<usize>| -> Vec<u32> {
            let layout = super::super::RecordLayout::new(
                2 * seats,
                layers,
                held.len() * element,
                element,
                0,
            );
            let mut buffer = vec![0_u32; usize::try_from(layout.bytes()).unwrap() / 4];
            for slot in 0..2 * seats {
                for layer in 0..layers {
                    let base = usize::try_from(layout.state(slot, layer)).unwrap() / 4;
                    for (index, head) in held.clone().enumerate() {
                        for at in 0..element {
                            buffer[base + index * element + at] = mark(slot, layer, head, at);
                        }
                    }
                }
            }
            buffer
        };
        let whole = records(0..heads);
        let compact = records(first..first + owned);
        let page = |buffer: &[u32], layout: &PageLayout| -> Vec<u32> {
            layout
                .states
                .iter()
                .flat_map(|run| buffer[run.offset / 4..(run.offset + run.bytes) / 4].to_vec())
                .collect()
        };
        let shape = |slot: usize, span: usize, owned_heads: Option<(usize, usize)>| PageShape {
            slot,
            recurrent_layers: layers,
            state_span: span,
            head_elements: element,
            window_span: element,
            history: 0,
            owned: owned_heads,
            ring: 0,
            record_align: 0,
        };
        for slot in 0..2 * seats {
            let from_whole =
                page_layout(shape(slot, heads * element, Some((first, owned)))).unwrap();
            let from_compact = page_layout(shape(slot, owned * element, None)).unwrap();
            assert_eq!(from_compact.states.len(), 1);
            assert_eq!(from_compact.bytes, from_whole.bytes);
            // each card's window sits past its own states; the page carries the same bytes of it
            assert_eq!(from_compact.window.bytes, from_whole.window.bytes);
            assert_eq!(
                page(&compact, &from_compact),
                page(&whole, &from_whole),
                "{slot}"
            );
        }
    }

    /// **The drafter's section closes the page** (ADR-0053 amendment of 2026-10-25): the state and
    /// window runs are where they were without it, and the section starts where the window ends —
    /// so a page taken without a drafter still restores its state on a card that has one. A section
    /// that is not whole copy granules is refused.
    ///
    /// **Mutation.** Put the section first, or leave it out of `bytes`: a row moves.
    #[test]
    fn the_drafter_section_closes_the_page() {
        let plain = page_layout(qwen(2, None)).unwrap();
        let ring = 5 * 2 * 2048 * 2048;
        let drafted = page_layout(PageShape {
            ring,
            ..qwen(2, None)
        })
        .unwrap();
        assert_eq!(drafted.states, plain.states);
        assert_eq!(drafted.window, plain.window);
        assert_eq!(drafted.bytes, plain.bytes + ring);
        assert_eq!(drafted.ring_offset(), plain.bytes);
        assert_eq!(plain.ring_offset(), plain.bytes);
        assert!(
            page_layout(PageShape {
                ring: ring + 16,
                ..qwen(2, None)
            })
            .is_err()
        );
    }

    /// **A shape the copy program cannot move whole is refused**, never copied short: a state run of part of a
    /// granule, or no recurrent layer. A window of part of a granule is copied rounded up inside its record.
    #[test]
    fn a_page_that_is_not_whole_granules_is_refused() {
        let mut shape = qwen(0, None);
        shape.state_span = 3;
        assert!(page_layout(shape).is_err());
        let mut shape = qwen(0, None);
        shape.recurrent_layers = 0;
        assert!(page_layout(shape).is_err());
        let mut shape = qwen(1, None);
        shape.window_span = 3;
        let layout = page_layout(shape).unwrap();
        assert_eq!(layout.window.bytes, COPY_GRANULE);
        let records = super::super::RecordLayout::new(2, 48, 48 * 128 * 128, 3, 0);
        assert!((layout.window.offset + layout.window.bytes) as u64 <= 2 * records.stride());
    }

    /// Qwen4-35B-A3B's record: 30 recurrent layers of 32 value heads of 128 x 128, a window of 3 x 8,192, and past
    /// the windows the n-gram history (9 x 8,192) and ten sparse layers' rings of four 128-wide keys.
    fn qwen4(slot: usize, record_align: u64) -> PageShape {
        PageShape {
            slot,
            recurrent_layers: 30,
            state_span: 32 * 128 * 128,
            head_elements: 128 * 128,
            window_span: 3 * 8_192,
            history: 9 * 8_192 + 10 * 4 * 128,
            owned: None,
            ring: 0,
            record_align,
        }
    }

    /// **Qwen4-35B-A3B's page lays out whole and carries its rings**: the windows, the n-gram history and the ten
    /// sparse rings end half a granule short of a whole one (3,264,512 bytes), so the run is rounded up to 3,268,608
    /// over the record's tail, and it ends inside the slot's stride on a page-rounded and a granule-rounded layout,
    /// for every slot. The run reaches past the last ring, so a park or an image taken mid-block keeps its open keys.
    ///
    /// **Mutation caught:** a run that leaves the rings out (the windows and history alone), a run not rounded (the
    /// shape refused, as it was), or a stride that does not hold the round-up.
    #[test]
    fn a_routed_stream_page_rounds_its_rings_inside_its_record() {
        for align in [0, 2 << 20] {
            for slot in 0..4 {
                let shape = qwen4(slot, align);
                let layout = page_layout(shape).unwrap();
                let records = super::super::RecordLayout::new(
                    slot + 1,
                    shape.recurrent_layers,
                    shape.state_span,
                    shape.window_span,
                    align,
                )
                .with_history(shape.history);
                assert_eq!(records.windows_bytes(), 3_264_512);
                assert_eq!(layout.window.bytes, 3_268_608);
                assert_eq!(layout.window.bytes % COPY_GRANULE, 0);
                let rings_end = records.history(slot) + 4 * shape.history as u64;
                assert!((layout.window.offset + layout.window.bytes) as u64 >= rings_end);
                assert!(
                    (layout.window.offset + layout.window.bytes) as u64
                        <= records.slot(slot) + records.stride()
                );
                assert_eq!(layout.bytes, 30 * 32 * 128 * 128 * 4 + 3_268_608);
            }
        }
    }

    /// A host page for the store's tests: counts its zeroings.
    #[derive(Debug)]
    struct Counting {
        size: usize,
        zeroed: std::rc::Rc<std::cell::Cell<usize>>,
    }

    impl PageBuffer for Counting {
        fn page_size(&self) -> usize {
            self.size
        }
        fn page_va(&self) -> u64 {
            0x1000
        }
        fn zero_page(&mut self) -> io::Result<()> {
            self.zeroed.set(self.zeroed.get() + 1);
            Ok(())
        }
    }

    /// **No page is freed with a state in it, and a page given back says what is left in it** (critic L7): a release and a
    /// failed copy leave the zeroing to the copy that takes the page next; a trim zeroes a page that was written, and
    /// staging reuses a spare rather than allocating.
    ///
    /// **Mutation.** Give a page back as a fresh one (in `give_back`), or drop it in `trim` without zeroing: what is left or
    /// a count moves. Zero it as it is given back: the count is no longer zero there.
    #[test]
    fn a_page_given_back_says_what_is_left_and_is_zeroed_before_it_is_freed() {
        let whole = crate::kernels::dflash::RING_SNAPSHOT_POSITIONS;
        let zeroed = std::rc::Rc::new(std::cell::Cell::new(0));
        let page = |size| Counting {
            size,
            zeroed: std::rc::Rc::clone(&zeroed),
        };
        let mut store = SnapshotPages::<Counting>::default();
        store.stage(100, |size| Ok(page(size))).unwrap();
        assert_eq!(store.spare_count(), 1);
        // A spare that fits is reused: the allocator is not asked.
        store
            .stage(100, |_| Err(io::Error::other("not asked")))
            .unwrap();
        // a fill counts what is there, and ends where the system has no more
        let mut left = 2;
        store.fill(9, 100, |size| {
            left -= 1;
            (left >= 0)
                .then(|| page(size))
                .ok_or_else(|| io::Error::from(io::ErrorKind::OutOfMemory))
        });
        assert_eq!((store.spare_count(), left), (3, -1));
        store.fill(3, 100, |_| Err(io::Error::other("not asked")));
        store.trim(1);
        let taken = store.take_spare(100).unwrap();
        assert_eq!(taken.stale_positions(100), 0, "a fresh page holds nothing");
        store.hold(7, taken.buffer, 2048, 64, 100);
        assert_eq!(store.positions_of(7), Some(2048));
        assert_eq!(store.slot_of(7), Some(0), "the lowest free slot");
        // Its drafter count is read only under the layout it was taken under.
        assert_eq!(store.ring_of(7, 100), Some(64));
        assert_eq!(store.ring_of(7, 140), Some(0));
        assert!(store.release(7));
        assert!(!store.release(7));
        let taken = store.take_spare(100).unwrap();
        assert_eq!(
            [100, 90].map(|bytes| taken.stale_positions(bytes)),
            [64, whole],
            "what the last copy carried, a whole section's under another layout"
        );
        // A failed copy may have left anything.
        store.give_back(taken.buffer, 100, whole);
        assert_eq!(zeroed.get(), 0, "nothing is zeroed on the way back");
        store.stage(200, |size| Ok(page(size))).unwrap();
        assert_eq!(store.spare_count(), 2);
        store.trim(0);
        assert_eq!(store.spare_count(), 0);
        assert_eq!(
            zeroed.get(),
            1,
            "the written page is zeroed, the fresh one is not"
        );
    }

    /// **The store's end zeroes every page a state was copied into** (critic L7), the held ones and the spare ones, and
    /// no fresh one.
    ///
    /// **Mutation.** Leave the trim or the held pages out of the drop: a count is short.
    #[test]
    fn a_dropped_store_frees_no_page_with_a_state_in_it() {
        let zeroed = std::rc::Rc::new(std::cell::Cell::new(0));
        let page = || Counting {
            size: 100,
            zeroed: std::rc::Rc::clone(&zeroed),
        };
        let mut store = SnapshotPages::<Counting>::default();
        store.hold(1, page(), 256, 0, 100);
        store.hold(2, page(), 512, 0, 100);
        assert!(store.release(2));
        assert_eq!((store.held_count(), store.spare_count()), (1, 1));
        store.stage(200, |_| Ok(page())).unwrap();
        assert_eq!(zeroed.get(), 0);
        drop(store);
        assert_eq!(zeroed.get(), 2, "the held page and the spare one");
    }

    /// **A page handed to another request holds nothing of the one before it** (critic L7): one page of Qwen3.8 27B with its
    /// drafter passes through seven requests whose drafter contexts are longer, shorter, absent and as long, one of them
    /// a copy that failed. Behind each copy every row of the page is that request's own or zero.
    ///
    /// **Mutation.** Forget what a released page carried or a failed copy may have left (`stale_positions`), zero one
    /// position or one slot fewer (`ring_section_left`), or leave a run out of the copies (`runs`): a row of an earlier
    /// request stays.
    #[test]
    fn a_page_handed_on_holds_nothing_of_the_request_before() {
        use crate::kernels::dflash::{
            RING_SNAPSHOT_POSITIONS, RingWindow, ring_section_copies, ring_section_left,
        };
        const ROW: usize = 2_048;
        let mut shape = qwen(2, None);
        shape.ring = 10 * RING_SNAPSHOT_POSITIONS * ROW;
        let layout = page_layout(shape).unwrap();
        assert_eq!(layout.bytes % ROW, 0);
        let zeroed = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut store = SnapshotPages::<Counting>::default();
        let size = layout.bytes;
        store
            .stage(size, |size| Ok(Counting { size, zeroed }))
            .unwrap();
        // (whose copy wrote a row of the page last, zero none)
        let mut page = vec![0_u8; size / ROW];
        let mut write = |at: usize, bytes: usize, whose: u8| {
            page[at / ROW..(at + bytes) / ROW].fill(whose);
            page.clone()
        };
        let whole = RING_SNAPSHOT_POSITIONS;
        let requests = [
            (whole, true),
            (768, true),
            (1_024, false),
            (0, true),
            (1_500, true),
            (1_500, true),
            (3, true),
        ];
        for (request, (carried, lands)) in (1_u8..).zip(requests) {
            let spare = store.take_spare(size).unwrap();
            let stale = spare.stale_positions(size);
            for (offset, bytes) in ring_section_left(layout.ring, carried, stale) {
                write(layout.ring_offset() + offset, bytes, 0);
            }
            let mut now = Vec::new();
            for (at, run) in layout.runs() {
                now = write(at, run.bytes, request);
            }
            let window = RingWindow {
                seat_bytes: 0,
                seat: 0,
                first: 0,
                carried,
            };
            let section = layout.ring_offset() as u64;
            for (at, _, bytes) in ring_section_copies(&[(0, 0); 5], window, section, true) {
                now = write(usize::try_from(at).unwrap(), bytes, request);
            }
            let own = now.iter().filter(|whose| **whose == request).count();
            assert_eq!(own, layout.ring_offset() / ROW + 10 * carried);
            assert!(
                now.iter().all(|whose| [0, request].contains(whose)),
                "request {request} was handed a page with rows of an earlier one"
            );
            if lands {
                store.hold(u64::from(request), spare.buffer, 4_096, carried, size);
                assert!(store.release(u64::from(request)));
            } else {
                store.give_back(spare.buffer, size, whole);
            }
        }
    }

    /// **A failed allocation stages nothing and holds nothing** (critic M1).
    #[test]
    fn a_failed_allocation_stages_nothing() {
        let mut store = SnapshotPages::<Counting>::default();
        assert!(
            store
                .stage(100, |_| Err(io::Error::from(io::ErrorKind::OutOfMemory)))
                .is_err()
        );
        assert_eq!((store.spare_count(), store.held_count()), (0, 0));
    }

    /// **The restore checks the page, not an empty seat** (regression: the first card run's
    /// attach refused itself after `adopt_prefix` had mapped the blocks, and crossed as a lost
    /// device).
    ///
    /// **Mutation.** Add `&& state.held_blocks == 0` to `page_restorable`: the first row fails.
    #[test]
    fn a_restore_after_the_blocks_are_mapped_is_admitted() {
        let mapped = RestoreState {
            page_positions: Some(2048),
            positions: 2048,
            index: 1,
            seats: 4,
            held_blocks: 128,
        };
        assert!(
            page_restorable(&mapped),
            "the seat maps the handle's blocks by now"
        );
        assert!(!page_restorable(&RestoreState {
            positions: 1024,
            ..mapped
        }));
        assert!(!page_restorable(&RestoreState {
            page_positions: None,
            ..mapped
        }));
        assert!(!page_restorable(&RestoreState { index: 4, ..mapped }));
    }
}
