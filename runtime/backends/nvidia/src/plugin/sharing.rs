// =============================================================================
// File: sharing.rs
// Description: Prefix handles of one NVIDIA workspace (ABI groups 28 and 29): a handle freezes a seat's first
//              whole blocks of the shared pool under a reference count and carries a host copy of the seat's
//              recurrent state and convolution window at exactly those positions, so a seat that attaches
//              the handle stands there with its state folded there.
// Example: let published = shares.publish(&mut seats, &mut engine, &share)?;
// =============================================================================

//! **A hybrid seat cannot rewind**, so a prefix is only a hit together with the recurrent state at its
//! last position. A handle of such a seat therefore has a snapshot page (a dense seat's handle is its blocks
//! alone, with an empty page): published only for a seat that stands
//! exactly at the handle's positions, on the engine's own grid ([`StepEngine::snapshot_grid`]), while the store has a free
//! page; attached only at exactly its own positions. Pages live in host memory (`RESIDENCE_HOST`) and are counted
//! against the budget `set_snapshot_budget` states.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::driver::{DeviceBuffer, PinnedBuffer, PinnedPageMaker};
use crate::engine::EngineError;
use crate::plugin::error::{NvidiaHandleKind, NvidiaRefusal, NvidiaResult};
use crate::plugin::pinned_pool::{Filled, PinnedPagePool, PinnedPageSource};
use crate::plugin::seats::NvidiaSeatPool;
use crate::plugin::serving::{SnapshotCopy, StepEngine};
use tenta_cache::one_budget::OneBudget;
use tenta_device::plugin::repr::{PrefixHoldingRepr, PrefixShareRepr, SnapshotStoreRepr};

/// The most handles a workspace holds at once.
const MAX_PREFIX_HANDLES: usize = 4096;

/// **A snapshot page in page-locked host memory, perhaps still being copied.** The copy was queued on the engine's
/// stream (a tensor group's: on every rank's) when the page was published; `copy` completes it. Whoever reads the
/// bytes waits for it first ([`Self::settle`]). An attach restores the page into a seat without waiting: its copy back
/// into the cards is queued on the same streams, behind the publication's, and kept in `restores` until it completes.
/// Whoever gives the buffer back waits for every copy ([`Self::quiesce`]); a page dropped while a copy runs waits too,
/// so memory is never freed under a running copy. A copy that failed leaves the page unusable for good, and its buffer
/// is never reused nor freed: it stays allocated and page-locked, and its pool loses that page for the budget's life.
struct PinnedPage {
    buffer: Option<Arc<PinnedBuffer>>,
    copies: Copies,
}

impl PinnedPage {
    fn copying(buffer: Arc<PinnedBuffer>, copy: SnapshotCopy) -> Self {
        Self {
            buffer: Some(buffer),
            copies: Copies::publishing(copy),
        }
    }

    /// **Restores the page into `seat` without waiting**: the copy is queued on the engine's streams behind the
    /// publication's (whose copy need not have completed: the restore reads only after it), and the engine's later
    /// steps of the seat read the restored state. `Ok(false)` when the engine restores only synchronously, nothing
    /// written. The restores that completed are let go.
    fn restore_into<E: StepEngine>(
        &self,
        engine: &mut E,
        seat: usize,
        positions: usize,
    ) -> Result<bool, EngineError> {
        self.copies.check()?;
        let buffer = self
            .buffer
            .as_ref()
            .ok_or_else(|| EngineError("a pinned page without its buffer".into()))?;
        let Some(copy) = crate::plugin::serving::put_page_async(engine, seat, buffer, positions)?
        else {
            return Ok(false);
        };
        self.copies.restoring(copy);
        Ok(true)
    }

    /// The page's bytes, after the copy completed.
    fn bytes(&self) -> Result<&[u8], EngineError> {
        self.copies.settle()?;
        self.buffer
            .as_ref()
            .map(|buffer| buffer.as_slice())
            .ok_or_else(|| EngineError("a pinned page without its buffer".into()))
    }

    /// The buffer, for the pool, once no copy writes or reads it.
    fn into_buffer(mut self) -> Option<Arc<PinnedBuffer>> {
        self.copies.quiesce().ok()?;
        self.buffer.take()
    }
}

impl Drop for PinnedPage {
    fn drop(&mut self) {
        if self.copies.quiesce().is_err() {
            // a copy that did not complete may still write the buffer: it stays allocated
            std::mem::forget(self.buffer.take());
        }
    }
}

/// A handle's snapshot page: in ordinary host memory, or in page-locked memory its publication copied into
/// asynchronously.
enum Page {
    Host(Vec<u8>),
    Pinned(PinnedPage),
    /// A record on the card ([`RecordPage`]): the page never leaves device memory.
    Record(RecordPage),
}

impl Page {
    /// Whether the page carries no snapshot bytes (a dense handle is its blocks alone). A page-locked page is never
    /// empty, copied or still being copied.
    fn is_empty(&self) -> bool {
        match self {
            Self::Host(page) => page.is_empty(),
            Self::Pinned(_) | Self::Record(_) => false,
        }
    }

    /// Whether the page's publication has not failed (a failed page is not exported).
    fn bytes_ok(&self) -> bool {
        match self {
            Self::Host(_) => true,
            Self::Pinned(page) => page.copies.check().is_ok(),
            Self::Record(page) => page.copies.check().is_ok(),
        }
    }

    /// The page's length in bytes.
    fn len(&self) -> u64 {
        match self {
            Self::Host(page) => page.len() as u64,
            Self::Pinned(page) => page.buffer.as_ref().map_or(0, |b| b.len() as u64),
            Self::Record(page) => page.len(),
        }
    }

    /// Copies the page's bytes from `offset` into `into` (a record reads its device range; the others slice).
    fn read_into(&self, offset: usize, into: &mut [u8]) -> Result<(), EngineError> {
        match self {
            Self::Host(page) => copy_range(page, offset, into),
            Self::Pinned(page) => copy_range(page.bytes()?, offset, into),
            Self::Record(page) => page.read_into(offset, into),
        }
    }
}

fn copy_range(page: &[u8], offset: usize, into: &mut [u8]) -> Result<(), EngineError> {
    let end = offset
        .checked_add(into.len())
        .filter(|end| *end <= page.len())
        .ok_or_else(|| EngineError("a window past the snapshot page".into()))?;
    into.copy_from_slice(&page[offset..end]);
    Ok(())
}

/// **A snapshot page held as a record on the card** (plan S5; on unified memory the only store): a device buffer
/// charged to the store's [`OneBudget`], written by a device-to-device copy queued on the engine's stream when the
/// page is published and read back into a seat by one queued the same way. No host byte is touched; a host export (the
/// transfer image) reads the record's device range. Waits as [`PinnedPage`] does: whoever gives the buffer back waits
/// for every copy, a copy that failed leaves the buffer allocated and charged for good.
struct RecordPage {
    record: Option<Record>,
    copies: Copies,
}

/// A record's buffer and what the budget charged for it.
struct Record {
    buffer: DeviceBuffer,
    charge: u64,
}

impl RecordPage {
    fn len(&self) -> u64 {
        self.record.as_ref().map_or(0, |r| r.buffer.len() as u64)
    }

    fn read_into(&self, offset: usize, into: &mut [u8]) -> Result<(), EngineError> {
        self.copies.settle()?;
        let record = self
            .record
            .as_ref()
            .ok_or_else(|| EngineError("a record without its buffer".into()))?;
        record
            .buffer
            .view(offset, into.len())
            .and_then(|view| view.read(into))
            .map_err(|error| EngineError(format!("snapshot record read: {error}")))
    }

    /// Restores the page into `seat` on the engine's stream without waiting; `Ok(false)` when the engine keeps no
    /// records, nothing written.
    fn restore_into<E: StepEngine>(
        &self,
        engine: &mut E,
        seat: usize,
        positions: usize,
    ) -> Result<bool, EngineError> {
        self.copies.check()?;
        let record = self
            .record
            .as_ref()
            .ok_or_else(|| EngineError("a record without its buffer".into()))?;
        let Some(copy) =
            crate::plugin::serving::put_page_record(engine, seat, &record.buffer, positions)?
        else {
            return Ok(false);
        };
        self.copies.restoring(copy);
        Ok(true)
    }

    /// The record, for the store, once no copy writes or reads it.
    fn into_record(mut self) -> Option<Record> {
        self.copies.quiesce().ok()?;
        self.record.take()
    }
}

impl Drop for RecordPage {
    fn drop(&mut self) {
        if self.copies.quiesce().is_err() {
            // a copy that did not complete may still write the buffer: it stays allocated
            std::mem::forget(self.record.take());
        }
    }
}

/// The copies in flight on one page: the publication's, the restores that read it, and why one failed.
struct Copies {
    copy: RefCell<Option<SnapshotCopy>>,
    /// The restores into seats that read the page, possibly still running.
    restores: RefCell<Vec<SnapshotCopy>>,
    /// Why a copy failed, once one did.
    failed: RefCell<Option<EngineError>>,
}

impl Copies {
    fn publishing(copy: SnapshotCopy) -> Self {
        Self {
            copy: RefCell::new(Some(copy)),
            restores: RefCell::new(Vec::new()),
            failed: RefCell::new(None),
        }
    }

    /// The failure of an earlier copy, answered again by every call.
    fn check(&self) -> Result<(), EngineError> {
        match self.failed.borrow().as_ref() {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    /// Waits for the publication's copy, once; a failure is answered again by every later call.
    fn settle(&self) -> Result<(), EngineError> {
        self.check()?;
        let waited = self.copy.borrow().as_ref().map(SnapshotCopy::wait);
        if let Some(Err(error)) = waited {
            *self.failed.borrow_mut() = Some(error.clone());
            return Err(error);
        }
        self.copy.borrow_mut().take();
        Ok(())
    }

    /// Waits for the publication's copy and for every restore that reads the page.
    fn quiesce(&self) -> Result<(), EngineError> {
        self.settle()?;
        let restores = std::mem::take(&mut *self.restores.borrow_mut());
        for restore in &restores {
            if let Err(error) = restore.wait() {
                *self.failed.borrow_mut() = Some(error.clone());
                return Err(error);
            }
        }
        Ok(())
    }

    /// A restore that reads the page is now in flight; the ones that completed are let go.
    fn restoring(&self, copy: SnapshotCopy) {
        let mut restores = self.restores.borrow_mut();
        restores.retain(|restore| !restore.is_complete());
        restores.push(copy);
    }
}

/// **A card's snapshot pages**: [`PinnedPageMaker`]'s, or (a test's knob) every registration refused, as a system short
/// of lockable memory refuses it.
#[derive(Clone)]
pub(crate) struct PinnedSnapshotPages {
    maker: PinnedPageMaker,
    #[cfg(test)]
    refuse_registration: bool,
}

impl PinnedPageSource for PinnedSnapshotPages {
    /// Shared with the stages' threads that a copy runs on.
    type Page = Arc<PinnedBuffer>;

    fn make(&self) -> Result<Arc<PinnedBuffer>, EngineError> {
        #[cfg(test)]
        if self.refuse_registration {
            return Err(EngineError(
                "cuMemHostRegister: refused by the test's knob".into(),
            ));
        }
        self.maker
            .make()
            .map(Arc::new)
            .map_err(|error| EngineError(format!("{error}")))
    }
}

/// One published handle: the blocks it holds, the positions they cover, who may attach it and the page.
struct SharedPrefix {
    blocks: Vec<u32>,
    positions: u64,
    scope: u32,
    owner: (u64, u64),
    page: Page,
}

/// **The handles of one workspace and its snapshot budget.**
#[derive(Default)]
pub(crate) struct PrefixShares {
    held: BTreeMap<u64, SharedPrefix>,
    /// The host bytes the pages may take (zero: the store is off).
    budget: u64,
    /// The page-locked pages asynchronous publications copy into (empty when the engine has none to offer).
    pool: PinnedPagePool<PinnedSnapshotPages>,
    /// What the last fill made of the budget's pages.
    filled: Option<Filled>,
    /// A test's knob: every page registration of the next fill refused.
    #[cfg(test)]
    refuse_registration: bool,
    /// The records on the card that replace the pages above ([`Self::keep_records_on_device`]); `None`: host pages.
    records: Option<RecordStore>,
}

/// The bytes a record is charged in: the card's granule (every allocation of a card is whole granules).
const RECORD_GRANULE: u64 = 2 << 20;

/// **The records of one workspace and their budget** (plan S5): every record is charged to a [`OneBudget`] the
/// store's budget sizes, a record that was given back stays allocated for the next publication (hysteresis) while
/// the store holds more records than it keeps free, and a card that refuses a record shrinks the budget
/// ([`OneBudget::refused`]) and answers a miss, never a failure.
pub(super) struct RecordStore {
    budget: OneBudget,
    free: Vec<Record>,
}

impl RecordStore {
    pub(super) fn new(bytes: u64) -> Self {
        Self {
            budget: OneBudget::new(bytes, RECORD_GRANULE),
            free: Vec::new(),
        }
    }

    /// Bytes the budget has lost to refused records (`pool_shrunk=`).
    #[cfg(test)]
    pub(super) fn pool_shrunk(&self) -> u64 {
        self.budget.pool_shrunk()
    }

    /// [`Self::take`] for a test: whether a record came, `false` a miss.
    #[cfg(test)]
    pub(super) fn took<E: StepEngine>(
        &mut self,
        engine: &E,
        page: u64,
    ) -> Result<bool, EngineError> {
        self.take(engine, page).map(|record| record.is_some())
    }

    /// A record for one page: a free one, else a new buffer under the budget. `None` is a miss (the budget is out,
    /// or the card refused and the budget shrank).
    fn take<E: StepEngine>(
        &mut self,
        engine: &E,
        page: u64,
    ) -> Result<Option<Record>, EngineError> {
        if let Some(record) = self.free.pop() {
            return Ok(Some(record));
        }
        // a budget a refused page shrank takes back what the card can give again before the next page
        if self.budget.pool_shrunk() > 0 {
            self.budget
                .recovered(engine.device_free_bytes().unwrap_or(0));
        }
        let Ok(grant) = self.budget.request(page) else {
            return Ok(None);
        };
        let charge = grant.bytes();
        match engine.snapshot_record_page() {
            Ok(Some(buffer)) => {
                self.budget.mapped(grant);
                Ok(Some(Record { buffer, charge }))
            }
            Ok(None) => {
                self.budget.cancelled(grant);
                Err(EngineError("this engine keeps no snapshot records".into()))
            }
            Err(_) => {
                let free = engine.device_free_bytes().unwrap_or(0);
                let _ = self.budget.refused(grant, free);
                Ok(None)
            }
        }
    }

    /// A record nobody wrote or read: kept for the next publication.
    fn untake(&mut self, record: Record) {
        self.free.push(record);
    }

    /// A record whose page left the store: kept free while the store holds at least as many records as are free, else
    /// given back to the card.
    fn recycle(&mut self, record: Record, live: u64) {
        if (self.free.len() as u64) < live.max(1) {
            self.free.push(record);
        } else {
            self.budget.unmapped(record.charge);
        }
    }
}

fn engine_failed(call: &'static str) -> impl Fn(EngineError) -> NvidiaRefusal {
    move |_| NvidiaRefusal::Driver { call, code: -1 }
}

impl PrefixShares {
    /// **Renames every block a handle holds that a compaction moved** (`NvidiaSeatPool::renumber_below`'s `(from, to)`): the
    /// handle reads the moved bytes at their new block, as every seat does.
    pub(crate) fn renumber(&mut self, moves: &[(u32, u32)]) {
        if moves.is_empty() {
            return;
        }
        let renamed: BTreeMap<u32, u32> = moves.iter().copied().collect();
        for prefix in self.held.values_mut() {
            for block in &mut prefix.blocks {
                if let Some(to) = renamed.get(block) {
                    *block = *to;
                }
            }
        }
    }

    /// Whether a snapshot may ever be published here.
    pub(crate) const fn is_on(&self) -> bool {
        self.budget > 0
    }

    /// The pages the budget holds at `page` bytes a page.
    fn pages(&self, page: u64) -> u64 {
        match &self.records {
            Some(records) => records
                .budget
                .p_effective()
                .checked_div(page.div_ceil(RECORD_GRANULE) * RECORD_GRANULE)
                .unwrap_or(0),
            None => self.budget.checked_div(page).unwrap_or(0),
        }
    }

    /// **Keeps the snapshot pages as records on the card** (plan S5, ADR-0067), in place of host pages: the budget
    /// `set_snapshot_budget` states is then device bytes charged to a [`OneBudget`]. Reached only from tests until
    /// the host's flip (S2); refused while any snapshot is held.
    #[cfg(test)]
    pub(crate) fn keep_records_on_device(&mut self) -> NvidiaResult<()> {
        if !self.held.is_empty() {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Model));
        }
        self.records = Some(RecordStore::new(self.budget));
        Ok(())
    }

    /// **`set_snapshot_budget`**: refused `BUSY` while any snapshot is held, because the host's records of
    /// those handles would have no state to attach.
    pub(crate) fn set_budget(&mut self, bytes: u64) -> NvidiaResult<()> {
        if !self.held.is_empty() {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Model));
        }
        self.budget = bytes;
        if self.records.is_some() {
            self.records = Some(RecordStore::new(bytes));
        }
        Ok(())
    }

    /// **Fills the pool of page-locked pages** for the budget just set, outside any publication: every page the budget
    /// holds allocated, written and registered now on several threads ([`crate::plugin::pinned_pool::FILL_THREADS`]),
    /// every page of an earlier budget freed first. A page the system will not page-lock (or every page, for an engine
    /// with none to offer) is ordinary: its publications copy synchronously. One line names the fill:
    /// `tenta-backend-nvidia snapshot_pool pages=.. registered=.. ordinary=.. reason=.. fill_ms=..`.
    pub(crate) fn prepare_pool<E: StepEngine>(&mut self, engine: &E) {
        if self.records.is_some() {
            // records are device buffers taken on the first publication: no pinned page is made
            return;
        }
        let page = crate::plugin::serving::page_bytes(engine);
        let started = std::time::Instant::now();
        let maker = engine.snapshot_page_maker().map(|maker| {
            maker.map(|maker| PinnedSnapshotPages {
                maker,
                #[cfg(test)]
                refuse_registration: self.refuse_registration,
            })
        });
        let (maker, unoffered) = match maker {
            Ok(maker) => (maker, None),
            Err(error) => (None, Some(error.0)),
        };
        // the old budget's pages go back before the new one's are made
        self.pool.configure(0, page, None);
        self.pool.configure(self.budget, page, maker);
        let mut filled = self.pool.fill();
        if let Some(unoffered) = unoffered
            && filled.pages > 0
        {
            // the engine's own refusal is the reason, not the generic "no pinned page"
            filled.reason = Some(unoffered);
        }
        if filled.pages > 0 {
            eprintln!(
                "tenta-backend-nvidia snapshot_pool pages={} registered={} ordinary={} reason={} page_bytes={page} \
                 fill_ms={:.1}",
                filled.pages,
                filled.registered,
                filled.ordinary(),
                filled
                    .reason
                    .as_deref()
                    .map_or_else(|| "none".to_owned(), |reason| format!("\"{reason}\"")),
                started.elapsed().as_secs_f64() * 1e3
            );
        }
        self.filled = Some(filled);
    }

    /// What the last fill made of the budget's pages, for a test.
    #[cfg(test)]
    pub(crate) const fn filled(&self) -> Option<&Filled> {
        self.filled.as_ref()
    }

    /// A test's knob: every page registration of the next fill is refused, as a system short of lockable memory
    /// refuses it.
    #[cfg(test)]
    pub(crate) const fn refuse_page_registration(&mut self) {
        self.refuse_registration = true;
    }

    /// Under `--diagnostics nvidia-snapshot-pool-trace`, one line a page copied out of the cards or back into them: how, and
    /// the time the call took.
    fn trace_copy(&self, what: &str, took: std::time::Duration) {
        if crate::diagnostics::snapshot_pool_trace_on() {
            eprintln!(
                "tenta-backend-nvidia snapshot {what}: {:.2} ms",
                took.as_secs_f64() * 1e3
            );
        }
    }

    /// The handles that carry a snapshot page.
    fn live_pages(&self) -> u64 {
        self.held
            .values()
            .filter(|held| !held.page.is_empty())
            .count() as u64
    }

    /// The page of a seat: queued into a page-locked page of the pool when it has a free one (the copy is
    /// ordered on the engine's stream, so the page is the seat's state at this call), else read synchronously.
    ///
    /// With `interior` (the rows from the start of the seat's last prompt pass to the boundary asked) the page is the
    /// state at that boundary, taken from the engine's staging instead of the live state.
    fn take_page<E: StepEngine>(
        &mut self,
        engine: &E,
        seat: usize,
        interior: Option<(u32, u64)>,
    ) -> Result<Option<Page>, EngineError> {
        if let Some(records) = self.records.as_mut()
            && interior.is_none()
        {
            let page = crate::plugin::serving::page_bytes(engine);
            let Some(record) = records.take(engine, page)? else {
                return Ok(None);
            };
            return match engine.snapshot_slot_record(seat, &record.buffer) {
                Ok(Some(copy)) => Ok(Some(Page::Record(RecordPage {
                    record: Some(record),
                    copies: Copies::publishing(copy),
                }))),
                Ok(None) => {
                    records.untake(record);
                    Err(EngineError("this engine keeps no snapshot records".into()))
                }
                // the engine drained its stream before it refused, so no copy still writes the record
                Err(error) => {
                    records.untake(record);
                    Err(error)
                }
            };
        }
        let started = std::time::Instant::now();
        if let Some(buffer) = self.pool.take() {
            let queued = match interior {
                Some((rows, _)) => engine.snapshot_interior_async(seat, rows, &buffer),
                None => engine.snapshot_slot_async(seat, &buffer),
            };
            match queued {
                Ok(Some(copy)) => {
                    self.trace_copy("publication queued", started.elapsed());
                    return Ok(Some(Page::Pinned(PinnedPage::copying(buffer, copy))));
                }
                Ok(None) => self.pool.give_back(buffer),
                // the engine drained its stream before it refused, so no copy still writes the buffer
                Err(error) => {
                    self.pool.give_back(buffer);
                    return Err(error);
                }
            }
        }
        let page = match interior {
            Some((rows, position)) => {
                crate::plugin::serving::take_interior_page(engine, seat, rows, position)
            }
            None => crate::plugin::serving::take_page(engine, seat),
        }
        .map(|page| Some(Page::Host(page)));
        self.trace_copy("publication synchronous", started.elapsed());
        page
    }

    /// Gives a handle's page back, once it left the store: a page-locked page to the pool once its copy is done (the
    /// pool keeps it for the next publication), a record to its store.
    fn recycle(&mut self, page: Page) {
        let live = self.live_pages();
        match page {
            Page::Pinned(page) => {
                if let Some(buffer) = page.into_buffer() {
                    self.pool.give_back(buffer);
                }
            }
            Page::Host(_) => {}
            Page::Record(page) => {
                if let (Some(record), Some(records)) = (page.into_record(), self.records.as_mut()) {
                    records.recycle(record, live);
                }
            }
        }
    }

    /// **`get_snapshot_store`**.
    pub(crate) fn store<E: StepEngine>(&self, engine: &E) -> SnapshotStoreRepr {
        let page = crate::plugin::serving::page_bytes(engine);
        let grid = engine.snapshot_grid();
        let flag = |held: bool, flag: u32| if held { flag } else { 0 };
        SnapshotStoreRepr {
            struct_size: std::mem::size_of::<SnapshotStoreRepr>(),
            page_bytes: page,
            pages: self.pages(page),
            held: self.held.len() as u64,
            grid_positions: grid.positions,
            residence: if self.records.is_some() {
                SnapshotStoreRepr::RESIDENCE_DEVICE
            } else {
                SnapshotStoreRepr::RESIDENCE_HOST
            },
            // In-pass snapshots are promised only where the engine keeps the staging: a pass wider than the grid
            // (1,024 rows against 256) on one card, or the one place of a Nano prompt.
            flags: flag(
                engine.interior_snapshots(),
                SnapshotStoreRepr::FLAG_IN_PASS_SNAPSHOTS,
            ) | flag(grid.cuts_exact, SnapshotStoreRepr::FLAG_STANDING_CUT_EXACT),
        }
    }

    /// **`publish_prefix`**: 1 published; 0 (a miss with no effect) for a store without a free page, a count
    /// that is not whole blocks on the grid, or a seat that does not stand exactly there; a handle already
    /// live is refused.
    pub(crate) fn publish<E: StepEngine>(
        &mut self,
        seats: &mut NvidiaSeatPool,
        engine: &E,
        share: &PrefixShareRepr,
    ) -> NvidiaResult<u32> {
        let seat = usize::try_from(share.slot).map_err(|_| NvidiaRefusal::TooLarge)?;
        seats.admit(seat)?;
        if self.held.contains_key(&share.handle) {
            return Err(NvidiaRefusal::InvalidCall(
                "a prefix handle the host already published",
            ));
        }
        let positions = share.positions;
        // **the pool's own table block** (`NvidiaSeatPool::block`): a sequence-sliced pair's is `16 · s` positions
        // (ADR-0049 amendment of 2026-12-15), so a prefix is counted in those blocks, never in sixteens
        let block = seats.block() as u64;
        if self.held.len() >= MAX_PREFIX_HANDLES
            || positions == 0
            || !positions.is_multiple_of(block)
            || !positions.is_multiple_of(engine.snapshot_grid().positions)
        {
            return Ok(0);
        }
        // A seat that rewinds (the dense engine) has no state to carry: its handle is its blocks alone and costs no
        // page. A hybrid seat needs a free page of the budget.
        let page_bytes = crate::plugin::serving::page_bytes(engine);
        // A hybrid seat must stand exactly where its state page was taken; a dense seat may stand further (its
        // first blocks are what the handle freezes, and it never writes them again).
        let held = seats.held(seat) as u64;
        // A hybrid seat that stands further may still publish a boundary inside the pass that took it there, when the
        // engine kept that boundary's page (a miss otherwise).
        let interior = if page_bytes != 0 && held > positions {
            engine
                .interior_rows(seat, positions)
                .map(|rows| (rows, positions))
        } else {
            None
        };
        if held != positions && interior.is_none() && (page_bytes != 0 || held < positions) {
            return Ok(0);
        }
        // a longer prompt would go on from another state than the one the seat has
        if page_bytes != 0 && interior.is_none() && !engine.stands_in_a_prompt(seat) {
            return Ok(0);
        }
        // a seat of ring lanes shares the window its own end reads, so it publishes only where it stands (ABI 73's
        // `prefix-at-own-end`; ADR-0069 amendment of 2026-12-05, decision 7)
        if seats.lanes() > 1 && held != positions {
            return Ok(0);
        }
        let page = if page_bytes == 0 {
            Page::Host(Vec::new())
        } else if self.held.len() as u64 >= self.pages(page_bytes) {
            return Ok(0);
        } else {
            match self.take_page(engine, seat, interior) {
                Ok(Some(page)) => page,
                // no record could be had: a miss with no effect
                Ok(None) => return Ok(0),
                // a boundary the engine no longer holds is a miss, not a failure
                Err(_) if interior.is_some() => return Ok(0),
                Err(error) => return Err(engine_failed("engine-snapshot-slot")(error)),
            }
        };
        let blocks = match seats.share(
            seat,
            usize::try_from(positions / block).map_err(|_| NvidiaRefusal::TooLarge)?,
        ) {
            Ok(blocks) => blocks,
            Err(_) => {
                self.recycle(page);
                return Ok(0);
            }
        };
        self.held.insert(
            share.handle,
            SharedPrefix {
                blocks,
                positions,
                scope: share.scope,
                owner: (share.owner_tenant, share.owner_context),
                page,
            },
        );
        Ok(1)
    }

    /// **`attach_prefix`**: the positions attached, or 0 (no effect) for an unknown handle, a foreign request
    /// or a count other than the handle's own; a seat that holds anything is refused. `ring_room` makes the room the
    /// seat's drafter ring wants (`ServedModel::make_ring_room`) once the seat's rows are written and before a page starts
    /// its drafter context. A handle of blocks alone (a dense model's) starts it empty at the prefix's end, its ring taken
    /// by the first pass that feeds it. A handle of a pool of ring lanes attaches only at its own end (ABI 73), every lane's part
    /// mapped from the head that end begins it at and each lane's row written with its origin; anywhere behind it is a
    /// miss.
    pub(crate) fn attach<E: StepEngine>(
        &mut self,
        seats: &mut NvidiaSeatPool,
        engine: &mut E,
        share: &PrefixShareRepr,
        ring_room: impl FnOnce(&mut E, &mut NvidiaSeatPool) -> Result<(), EngineError>,
    ) -> NvidiaResult<u64> {
        let seat = usize::try_from(share.slot).map_err(|_| NvidiaRefusal::TooLarge)?;
        seats.admit(seat)?;
        let asking = (share.owner_tenant, share.owner_context);
        // A hybrid handle attaches only at exactly its own positions (its page is the state there), and so does a
        // handle of ring lanes (each ring holds only the window its end reads). A dense handle of one lane is its blocks
        // alone: any whole number of its first blocks attaches (the host asks for the longest prefix of the handle a
        // prompt shares, on its chunk grid).
        let ringed = seats.lanes() > 1;
        let block = seats.block() as u64;
        let Some(held) = self.held.get(&share.handle).filter(|held| {
            PrefixShareRepr::scope_admits(held.scope, held.owner, asking)
                && (held.positions == share.positions
                    || (!ringed
                        && held.page.is_empty()
                        && share.positions != 0
                        && share.positions < held.positions
                        && share.positions.is_multiple_of(block)))
        }) else {
            return Ok(0);
        };
        let positions = usize::try_from(share.positions).map_err(|_| NvidiaRefusal::TooLarge)?;
        // the handle's blocks the positions take: its first `positions / 16` on one lane, all of them on ring lanes
        let part = seats
            .image_block_count(positions)
            .and_then(|blocks| held.blocks.get(..blocks))
            .ok_or(NvidiaRefusal::InvalidCall(
                "a prefix handle holds fewer blocks than its positions take",
            ))?;
        if seats.held(seat) != 0 || seats.held_blocks(seat) != 0 {
            return Err(NvidiaRefusal::InvalidCall(
                "a prefix is attached to a seat that holds nothing",
            ));
        }
        // a page that restores the state needs a state page: none free is a miss with nothing adopted
        if !matches!(&held.page, Page::Host(page) if page.is_empty())
            && engine.state_pages_missing(&[seat]) > engine.state_pages_free()
        {
            return Ok(0);
        }
        let rows = seats.adopt(seat, positions, part)?;
        // **the attach opens a new request, before its first promise takes the seat back in** (`ServedModel::reserve_backed`):
        // a seat its last request left out of drafting would start no context here and draft nothing in this one (the review
        // of 2026-12-25)
        engine.drafter_leave_out(seat, false);
        let started = std::time::Instant::now();
        let restored = crate::plugin::serving::write_lane_rows(engine, &rows, ringed)
            .map_err(|(_, error)| error)
            .and_then(|()| {
                if matches!(&held.page, Page::Host(page) if page.is_empty()) {
                    Ok(())
                } else {
                    ring_room(engine, seats)
                }
            })
            .and_then(|()| match &held.page {
                // a handle of blocks alone brings nothing of a drafter's context: it starts where the seat stands, or the
                // seat drafts nothing for the rest of its request (a pass's rows would not continue the context it lacks)
                Page::Host(page) if page.is_empty() => {
                    engine.dflash_start_at(seat, positions);
                    Ok("none")
                }
                Page::Host(page) => crate::plugin::serving::put_page(engine, seat, page, positions)
                    .map(|()| "synchronous"),
                // a record is copied back into the seat on the engine's stream, device to device
                Page::Record(page) => {
                    if page.restore_into(engine, seat, positions)? {
                        Ok("record")
                    } else {
                        Err(EngineError("this engine keeps no snapshot records".into()))
                    }
                }
                // a page-locked page is restored on the engine's streams without waiting, else synchronously
                Page::Pinned(page) => {
                    if page.restore_into(engine, seat, positions)? {
                        Ok("queued")
                    } else {
                        page.bytes()
                            .and_then(|bytes| {
                                crate::plugin::serving::put_page(engine, seat, bytes, positions)
                            })
                            .map(|()| "synchronous")
                    }
                }
            });
        if let Ok(how) = restored
            && how != "none"
        {
            self.trace_copy(&format!("restore {how}"), started.elapsed());
        }
        if let Err(error) = restored {
            let _ = seats.release(seat);
            engine.dflash_admitted(seats.admitted());
            engine.dflash_release(seat);
            return Err(engine_failed("engine-restore-slot")(error));
        }
        Ok(share.positions)
    }

    /// The blocks and the snapshot page of the handle `share` names, when it is held, its scope admits the asker
    /// and it stands at the positions named (group 30's export).
    pub(crate) fn image_parts(&self, share: &PrefixShareRepr) -> Option<(&[u32], u64)> {
        let held = self.exportable(share)?;
        Some((held.blocks.as_slice(), held.page.len()))
    }

    /// Copies the held page of the handle `share` names from `offset` into `into`; `false` for a handle that is gone
    /// or no longer exportable, or a page that failed (a miss).
    pub(crate) fn copy_image_page(
        &self,
        share: &PrefixShareRepr,
        offset: usize,
        into: &mut [u8],
    ) -> bool {
        self.exportable(share)
            .is_some_and(|held| held.page.read_into(offset, into).is_ok())
    }

    /// **The handle `handle` as group 44's export reads it** (ADR-0069 step 3): its blocks, positions, scope, owner and
    /// whether it holds a snapshot page; `None` for a handle this workspace does not hold.
    pub(crate) fn held_prefix(
        &self,
        handle: u64,
    ) -> Option<tenta_pool_runtime::transfer::PrefixHeld> {
        self.held
            .get(&handle)
            .map(|held| tenta_pool_runtime::transfer::PrefixHeld {
                blocks: held.blocks.clone(),
                positions: held.positions,
                scope: held.scope,
                owner: held.owner,
                snapshot: !held.page.is_empty(),
            })
    }

    /// Copies handle `handle`'s page from `offset` into `into`; `false` for a handle that is gone or a page that failed.
    pub(crate) fn read_page(&self, handle: u64, offset: usize, into: &mut [u8]) -> bool {
        self.held
            .get(&handle)
            .is_some_and(|held| held.page.bytes_ok() && held.page.read_into(offset, into).is_ok())
    }

    /// **Where the card reads the handle's page whole** (`(address, bytes)`): a card record's device range, or the
    /// page-locked pages' host address (the card's under unified addressing); `Ok(None)` for a handle of no page; the
    /// miss's sentence for a page in pageable host memory (no copy's source) or one whose publication failed.
    pub(crate) fn page_spot(&self, handle: u64) -> Result<Option<(u64, u64)>, &'static str> {
        let held = self
            .held
            .get(&handle)
            .ok_or("an export of a handle this model does not hold")?;
        if !held.page.bytes_ok() {
            return Err("an export of a handle whose page's publication failed");
        }
        match &held.page {
            Page::Host(page) if page.is_empty() => Ok(None),
            Page::Host(_) => Err("an export of a handle whose page lies in pageable host memory"),
            Page::Pinned(page) => page
                .buffer
                .as_ref()
                .map(|buffer| Some((buffer.as_slice().as_ptr() as u64, buffer.len() as u64)))
                .ok_or("an export of a handle whose page has no buffer"),
            Page::Record(page) => page
                .record
                .as_ref()
                .map(|record| Some((record.buffer.address(), record.buffer.len() as u64)))
                .ok_or("an export of a handle whose record has no buffer"),
        }
    }

    fn exportable(&self, share: &PrefixShareRepr) -> Option<&SharedPrefix> {
        let held = self.held.get(&share.handle)?;
        let asking = (share.owner_tenant, share.owner_context);
        (PrefixShareRepr::scope_admits(held.scope, held.owner, asking)
            && held.positions == share.positions
            && held.page.bytes_ok())
        .then_some(held)
    }

    /// **`drop_prefix`**: the handle's references given back; 1 when it was held.
    pub(crate) fn drop_handle(
        &mut self,
        seats: &mut NvidiaSeatPool,
        share: &PrefixShareRepr,
    ) -> NvidiaResult<u32> {
        let seat = usize::try_from(share.slot).map_err(|_| NvidiaRefusal::TooLarge)?;
        seats.admit(seat)?;
        let Some(held) = self.held.get(&share.handle) else {
            return Ok(0);
        };
        // The references go back first and the handle only once they did: a handle forgotten before a refused
        // give-back would leave references nobody can return.
        seats.unshare(&held.blocks)?;
        if let Some(removed) = self.held.remove(&share.handle) {
            self.recycle(removed.page);
        }
        Ok(1)
    }

    /// **The blocks `share`'s handle names, for `spill_prefix`**: `None` for an absent handle and for one the asking scope
    /// may not reach (answered as an absent one).
    pub(crate) fn spillable(&self, share: &PrefixShareRepr) -> Option<Vec<u32>> {
        let held = self.held.get(&share.handle)?;
        let asking = (share.owner_tenant, share.owner_context);
        PrefixShareRepr::scope_admits(held.scope, held.owner, asking).then(|| held.blocks.clone())
    }

    /// **`get_prefix_holding`**: the blocks only the handle holds and the blocks only the seat holds.
    pub(crate) fn holding(
        &self,
        seats: &NvidiaSeatPool,
        share: &PrefixShareRepr,
    ) -> NvidiaResult<PrefixHoldingRepr> {
        let seat = usize::try_from(share.slot).map_err(|_| NvidiaRefusal::TooLarge)?;
        let handle_freeable = self
            .held
            .get(&share.handle)
            .map_or(0, |held| seats.sole_held(&held.blocks) as u64);
        Ok(PrefixHoldingRepr {
            struct_size: std::mem::size_of::<PrefixHoldingRepr>(),
            handle_freeable,
            seat_freeable: seats.seat_sole_held(seat)? as u64,
        })
    }
}
