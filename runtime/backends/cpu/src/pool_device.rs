// =============================================================================
// File: pool_device.rs
// Description: The CPU's view of the shared pool manager's device traits (ADR-0069 step 2b, B3, step 4): a device whose key/value arenas are backed in extents of blocks of sixteen positions (`kv_arena`) against the load's account, with no host store and no registered regions, whose copy queue is the shared host copy thread (the disk tier, `kv_tier`), whose room is the ledger's and whose every word is at rest when it returns.
// Example: cargo test -p tenta-backend-cpu --lib pool_device
// =============================================================================
#![allow(dead_code)] // no pool road calls it before the CPU adopts the shared manager

//! **What this is.** `tenta-pool-runtime` declares what a device gives the shared seat and
//! key/value pool manager. This file is the CPU's answer, each call the one the CPU makes today,
//! and most of them nothing: a CPU seat is a record in host memory (`seat_lifecycle`), and its
//! key/value caches are blocks of its load's arenas (`kv_arena`, ADR-0069 B3), handed out by the
//! shared pool's block table, the arenas backed in extents through the manager (`back_kv`), each
//! extent a grant of the load's account where it has one (ADR-0069 step 4).
//!
//! | Trait call | On the CPU |
//! |---|---|
//! | the caps | extents, no host extents, a copy queue and spills as its jobs (the disk tier, `kv_tier`), unified, credit at the unmap, zeroed at the map |
//! | the arena's `geometry` | the load's pool: a key and a value arena an attention layer, keys first, blocks of sixteen positions, extents of `kv_arena::CPU_EXTENT_PLANE_BYTES`; none without a pool |
//! | the arena's `account` | the workspace's account of the device's one ledger (`budget_account`) |
//! | `map_extent` | each arena's plane allocated zeroed against a grant of the account (`CpuKvArenas::map_extent`) |
//! | `map_host_extent` | refused `INVALID`: no host extents |
//! | `unmap_extent` | each arena's plane freed and its grant unmapped (`CpuKvArenas::unmap_extent`) |
//! | `retired` | 0: a record's bytes are credited when it is dropped, nothing is parked |
//! | `free_now` | the ledger's own room source, `MemAvailable` less the resident reserve |
//! | where a place is | a block's address in the one flat space of every arena (`arena × span + block × block bytes + offset`), for a backed block; a record has none |
//! | `quiesce` | nothing to wait: a word's threads are joined before it returns |
//! | `in_flight` | at rest: no verify and no chained step (groups 22 and 41 absent), and group 35's step completes inside its enqueue |
//! | `copy_now` | the card half: a copy between two card blocks (a relocation's move) is a memory copy between planes; a copy naming the disk tier is refused (the tier's copies are jobs of the host copy queue) |
//! | `send_row` | a pool row: its record reads the row again at its next pass (`KvRecord::refresh`); any other table refused |
//! | the engine hooks | nothing: no draft runs ahead, no drafter, no ring |
//! | the move holds | none: the CPU declares no group 30, 43 or 44 |
//!
//! **Not implemented, because the CPU has none**: the registered host regions. The copy queue is
//! the shared host copy thread over the arenas (`kv_tier`, ADR-0069 B3 step 2).
//!
//! **Not implemented yet**: the record demand. Its give-back takes no ask, and the CPU's
//! (`seat_lifecycle::give_back_idle`) is told what the asking record is short of; see the CPU's
//! amendment to the trait shape (`evidence/TF-P02-104/adr0069-device-trait-shape-20261118.md` §7).

use crate::encoder_load::{CpuResidentError, ResidentClass};
use crate::executor::CpuBackend;
use std::collections::BTreeSet;
use tenta_cache::device_ledger::Account;
use tenta_device::plugin::refusal::{ReasonRule, RefusalClass};
use tenta_device::plugin::repr::RefusalReasonRepr;
use tenta_pool_runtime::{
    ArenaGeometry, ArenaId, ComputeOrder, CopyOp, DeviceAddr, DeviceCaps, DeviceErrors,
    EngineHooks, InFlight, Loc, MapOutcome, MoveHolds, PoolArena, PoolConstants, PoolCut,
    PoolRefusal, Resolve, RowTable, UnmapCredit,
};

/// **The CPU's spill quantum in blocks**: AMD's `SPILL_BLOCKS`.
const CPU_SPILL_BLOCKS: usize = 64;

/// The prefix of the CPU's pool lines on stderr.
const LOG_PREFIX: &str = "tenta-backend-cpu";

/// **What the CPU has** for the shared manager: whole records in host memory, a copy queue (the
/// shared host copy thread, `kv_tier`) and spills as jobs on it to the key/value disk tier, where the
/// load has one (ADR-0069 B3 step 2). No host extent (the tier's slots are the queue's, never
/// memory) and no arena moves.
pub(crate) const CPU_CAPS: DeviceCaps = DeviceCaps {
    extents: true,
    arenas_move: false,
    host_extents: false,
    copy_queue: true,
    unified: true,
    unmap_credit: UnmapCredit::AtUnmap,
    spill_road: Some(tenta_pool_runtime::SpillRoad::CopyQueueJobs),
    zeroed_at_map: true,
    queue_loss_is_device_loss: false,
    registers_off_thread: false,
};

/// **The CPU's row of the manager's constants**: the placement report's block of positions, the
/// page as granule, AMD's spill figures (its quantum, its step's and its import's waits: the tier's
/// spills are jobs as AMD's are), and nothing of extents, copies or a host store (the disk tier's
/// slots are the copy queue's, `kv_tier`).
pub(crate) fn cpu_constants(prompt_pass: usize) -> PoolConstants {
    let page = crate::placement::page_bytes().max(1);
    PoolConstants {
        extents: tenta_cache::kv_extents::ExtentConstants {
            extent_bytes: crate::kv_arena::CPU_EXTENT_PLANE_BYTES,
            granule: page,
            page_bytes: page,
            block_positions: crate::placement::CPU_CACHE_BLOCK_POSITIONS,
            most_pieces: 0,
            extents_in_p: 0,
        },
        spill: Some(tenta_pool_runtime::SpillConstants {
            spill_blocks: CPU_SPILL_BLOCKS,
            step_spill_wait: std::time::Duration::from_millis(20),
            import_spill_wait: std::time::Duration::from_secs(10),
        }),
        copies_a_compute_submit: 0,
        prompt_pass,
        store: None,
        log_prefix: LOG_PREFIX,
    }
}

/// **The CPU's refusal of a pool word** (the device's one error type): a room refusal is the
/// ordinary `BUSY`, a claim the pool never holds `INVALID`, and the two import refusals `INVALID`
/// too, since the CPU imports no image.
pub(crate) fn cpu_pool_refusal(refusal: PoolRefusal) -> CpuResidentError {
    match refusal {
        // memory by rule, not by the words: the manager's sentence is not the CPU's to word
        PoolRefusal::RoomShort { detail, .. } => CpuResidentError {
            rule: ReasonRule::Fixed(RefusalReasonRepr::MEMORY),
            ..CpuResidentError::busy(detail)
        },
        PoolRefusal::NeverHolds { detail } => CpuResidentError::invalid(detail),
        // the manager's own fault, by name, recorded `OTHER` (the closed class set has no internal
        // class; never answered here: the CPU has no arena). A departure from this backend's rule that
        // a fault not the request's is `BUSY` recorded `OTHER`: a broken invariant does not clear by
        // asking again, so it is not retried
        PoolRefusal::Fault { detail } => CpuResidentError {
            rule: ReasonRule::Fixed(RefusalReasonRepr::OTHER),
            ..CpuResidentError::invalid(format!("the pool manager's fault: {detail}"))
        },
        import @ (PoolRefusal::ImportShort { .. } | PoolRefusal::Landing { .. }) => {
            CpuResidentError::invalid(format!("the CPU imports no image: {import}"))
        }
        // the CPU has no block table: a table's refusal cannot arise, and would be the caller's
        PoolRefusal::Table(refusal) => CpuResidentError::invalid(refusal.to_string()),
    }
}

/// Whether `error` is the ordinary `BUSY` (the step-1 layer's class).
pub(crate) fn cpu_ordinary_busy(error: &CpuResidentError) -> bool {
    matches!(error.class, ResidentClass::Refusal(RefusalClass::Busy))
}

/// **How the CPU's table relocates blocks before a cut**: every held block past it onto the lowest free blocks
/// below, in order (`BlockTable::renumber_below`), so a moved record stays one run an extent, as its kernels read
/// it; the single-holder rule moves a row's blocks highest first onto the lowest free ones, one run a block. The
/// CPU shares no block, so the two move the same blocks.
const CPU_RELOCATION: tenta_pool_runtime::RelocationRule =
    tenta_pool_runtime::RelocationRule::RenumberBelow;

/// A word of extents asked of a device with no pool.
fn no_extents() -> CpuResidentError {
    CpuResidentError::invalid("the CPU device has no key/value pool to back in extents")
}

/// **The card half of `copy_now`**: every copy between two card blocks of `kv` (a relocation's move), a
/// memory copy between planes; a copy naming anything else (the disk tier, the stream window) refused by name.
fn copy_card(
    kv: Option<&crate::kv_arena::CpuKvArenas>,
    copies: &[CopyOp],
) -> Result<(), CpuResidentError> {
    if copies.is_empty() {
        return Ok(());
    }
    let kv =
        kv.ok_or_else(|| CpuResidentError::invalid("the CPU device has no pool a copy can name"))?;
    let place = |loc: Loc| match loc {
        Loc::Block {
            arena,
            block,
            offset,
        } => kv.resolve(arena.0 as usize, block, offset),
        Loc::Record { .. } | Loc::Region { .. } => None,
    };
    for copy in copies {
        let (Some(dst), Some(src)) = (place(copy.dst), place(copy.src)) else {
            return Err(CpuResidentError::invalid(
                "a copy names a place that is no backed card block of the CPU's pool",
            ));
        };
        kv.copy_card(dst, src, copy.bytes).map_err(|error| {
            CpuResidentError::invalid(format!(
                "the CPU copies card blocks only (the disk tier's copies are its queue's jobs): {error}"
            ))
        })?;
    }
    Ok(())
}

/// **The device a key/value pool backs and gives back its extents through** where no backend is at hand (a
/// record's growth and its release, under the pool's book): the pool's arenas and the load's account, the CPU
/// at rest, its copies the card half of `copy_now`.
pub(crate) struct KvArenaDevice<'a> {
    kv: &'a crate::kv_arena::CpuKvArenas,
    account: Option<&'a Account>,
}

impl<'a> KvArenaDevice<'a> {
    pub(crate) const fn new(
        kv: &'a crate::kv_arena::CpuKvArenas,
        account: Option<&'a Account>,
    ) -> Self {
        Self { kv, account }
    }
}

impl DeviceErrors for KvArenaDevice<'_> {
    type Error = CpuResidentError;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        cpu_pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        cpu_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        CpuPoolDevice::torn(error)
    }
}

impl PoolArena for KvArenaDevice<'_> {
    fn caps(&self) -> DeviceCaps {
        CPU_CAPS
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        self.kv.geometry()
    }

    fn account(&self) -> Option<&Account> {
        self.account
    }

    /// **The device's own room, read at the call through the load's account** (stage 3 of ADR-0069 step 4): this
    /// device is made under the pool's book with no backend at hand, so it asks the account's ledger
    /// (`Account::room_now`, the same reading as [`CpuPoolDevice`]'s); `None` with no account or no room source.
    fn room_now(&self) -> Option<u64> {
        self.account.and_then(Account::room_now)
    }

    fn map_extent(&mut self, index: u32) -> Result<MapOutcome, Self::Error> {
        self.kv
            .map_extent(index, self.account)
            .map_err(|error| CpuResidentError::invalid(error.to_string()))
    }

    fn unmap_extent(&mut self, index: u32) -> Result<bool, Self::Error> {
        Ok(self.kv.unmap_extent(index, self.account))
    }

    fn map_host_extent(&mut self, _index: u32) -> Result<bool, Self::Error> {
        Err(no_extents())
    }

    fn retired(&mut self) -> u64 {
        0
    }

    fn free_now(&mut self) -> u64 {
        tenta_cache::device_ledger::RoomSource::free_now(&crate::memory_budget::CpuRoom::default())
    }

    fn relocates_by(&self) -> tenta_pool_runtime::RelocationRule {
        CPU_RELOCATION
    }
}

impl Resolve for KvArenaDevice<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.kv.pieces(arena.0 as usize, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        match place {
            Loc::Block {
                arena,
                block,
                offset,
            } => self.kv.resolve(arena.0 as usize, block, offset),
            Loc::Record { .. } | Loc::Region { .. } => None,
        }
    }
}

impl ComputeOrder for KvArenaDevice<'_> {
    fn quiesce(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn in_flight(&self) -> InFlight {
        InFlight::default()
    }

    fn settle_copy_jobs(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn copy_now(&mut self, copies: &[CopyOp]) -> Result<(), Self::Error> {
        copy_card(Some(self.kv), copies)
    }

    fn send_row(&mut self, table: RowTable, at: usize, _bytes: &[u8]) -> Result<(), Self::Error> {
        match table {
            RowTable::Pool => {
                self.kv.note_row_at(at);
                Ok(())
            }
            _ => Err(CpuResidentError::invalid(
                "the CPU's kernels read no table of rows but its pool's",
            )),
        }
    }
}

impl PoolCut for KvArenaDevice<'_> {}

/// **The order of a relocation's moves on the CPU**: no copy of the tier's queue may read a block a move
/// writes, so blocks move only where no spill job of the pool is landing or leaving (read before the move).
pub(crate) struct KvMoveOrder {
    idle: bool,
}

impl KvMoveOrder {
    /// The order of a pool whose spill jobs are `idle` (none landing, none leaving).
    pub(crate) const fn new(idle: bool) -> Self {
        Self { idle }
    }
}

impl DeviceErrors for KvMoveOrder {
    type Error = CpuResidentError;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        cpu_pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        cpu_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        CpuPoolDevice::torn(error)
    }
}

impl tenta_pool_runtime::BlockMoveOrder for KvMoveOrder {
    fn jobs_idle(&self) -> bool {
        self.idle
    }

    fn order_before_block_moves(
        &mut self,
        _touched: &[(DeviceAddr, DeviceAddr)],
    ) -> Result<(), Self::Error> {
        if self.idle {
            Ok(())
        } else {
            Err(CpuResidentError::transfer_in_flight())
        }
    }
}

/// **The backing's host for a record's growth**: the pool (under the book's lock), its arenas and the load's
/// account. The CPU's records beside the pool are its seats' own buffers, so nothing of them is backed,
/// wanted or given back through the pool.
pub(crate) struct KvBacking<'a> {
    pool: &'a mut tenta_pool_runtime::SeatPool,
    kv: &'a crate::kv_arena::CpuKvArenas,
    account: Option<&'a Account>,
}

impl<'a> KvBacking<'a> {
    pub(crate) fn new(
        pool: &'a mut tenta_pool_runtime::SeatPool,
        kv: &'a crate::kv_arena::CpuKvArenas,
        account: Option<&'a Account>,
    ) -> Self {
        Self { pool, kv, account }
    }
}

impl DeviceErrors for KvBacking<'_> {
    type Error = CpuResidentError;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        cpu_pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        cpu_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        CpuPoolDevice::torn(error)
    }
}

impl tenta_pool_runtime::RecordDemand for KvBacking<'_> {
    fn record_granule(&self) -> Option<u64> {
        None
    }

    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        0
    }

    fn records_still_wanted(&self, _region: Option<usize>, _optional: bool) -> u64 {
        0
    }

    fn seat_record_charges(&self) -> tenta_pool_runtime::RecordCharges {
        tenta_pool_runtime::RecordCharges::default()
    }

    fn give_back_spare_records(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

impl tenta_pool_runtime::PoolHost for KvBacking<'_> {
    type Arena<'b>
        = KvArenaDevice<'b>
    where
        Self: 'b;

    fn pool_mut(&mut self) -> &mut tenta_pool_runtime::SeatPool {
        self.pool
    }

    fn pool_and_arena(&mut self) -> (&mut tenta_pool_runtime::SeatPool, Self::Arena<'_>) {
        (self.pool, KvArenaDevice::new(self.kv, self.account))
    }

    /// Never asked: the CPU's arenas never move.
    fn recut_wait(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// **The CPU device as the shared manager sees it**, for one workspace: the backend (its ledger and
/// its room), the workspace's account of the one byte budget, where it has one, and its key/value
/// pool, where its model has one.
pub(crate) struct CpuPoolDevice<'a> {
    backend: &'a CpuBackend,
    account: Option<&'a Account>,
    kv: Option<&'a crate::kv_arena::CpuKvArenas>,
}

impl<'a> CpuPoolDevice<'a> {
    pub(crate) const fn new(backend: &'a CpuBackend, account: Option<&'a Account>) -> Self {
        Self {
            backend,
            account,
            kv: None,
        }
    }

    /// The device over the workspace's key/value pool `kv` (its arenas' geometry and places).
    pub(crate) const fn with_kv(mut self, kv: &'a crate::kv_arena::CpuKvArenas) -> Self {
        self.kv = Some(kv);
        self
    }
}

impl DeviceErrors for CpuPoolDevice<'_> {
    type Error = CpuResidentError;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        cpu_pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        cpu_ordinary_busy(error)
    }

    /// The CPU's lost class (`DEVICE_LOST`), the sentence kept (never answered: the CPU has no
    /// arena, so no cut moves a block).
    fn torn(error: Self::Error) -> Self::Error {
        CpuResidentError {
            class: ResidentClass::Refusal(RefusalClass::DeviceLost),
            ..error
        }
    }
}

impl PoolArena for CpuPoolDevice<'_> {
    fn caps(&self) -> DeviceCaps {
        CPU_CAPS
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        self.kv
            .map_or_else(Vec::new, crate::kv_arena::CpuKvArenas::geometry)
    }

    fn account(&self) -> Option<&Account> {
        self.account
    }

    /// **The CPU's own room, read at the call** (stage 3 of ADR-0069 step 4; the contract of `PoolArena::room_now`):
    /// what the system has available less its reserve and every promise of the device's ledger not yet backed, never
    /// kept across a word; `None` where the operating system does not say. `SeatPool::give_floor` gives back to the
    /// lesser of it and the account's free bytes. Placement only: no bit moves.
    fn room_now(&self) -> Option<u64> {
        self.backend.said_room_now()
    }

    fn map_extent(&mut self, index: u32) -> Result<MapOutcome, Self::Error> {
        let kv = self.kv.ok_or_else(no_extents)?;
        kv.map_extent(index, self.account)
            .map_err(|error| CpuResidentError::invalid(error.to_string()))
    }

    fn unmap_extent(&mut self, index: u32) -> Result<bool, Self::Error> {
        Ok(self
            .kv
            .is_some_and(|kv| kv.unmap_extent(index, self.account)))
    }

    fn map_host_extent(&mut self, _index: u32) -> Result<bool, Self::Error> {
        Err(no_extents())
    }

    fn retired(&mut self) -> u64 {
        0
    }

    fn free_now(&mut self) -> u64 {
        self.backend.free_now()
    }

    fn relocates_by(&self) -> tenta_pool_runtime::RelocationRule {
        CPU_RELOCATION
    }
}

impl Resolve for CpuPoolDevice<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.kv
            .map_or_else(Vec::new, |kv| kv.pieces(arena.0 as usize, first, count))
    }

    /// A block of a backed extent resolves to its address in the arenas' one flat space; a record or a region
    /// resolves nowhere (a record is a buffer of its seat, the CPU registers no region).
    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        match place {
            Loc::Block {
                arena,
                block,
                offset,
            } => self
                .kv
                .and_then(|kv| kv.resolve(arena.0 as usize, block, offset)),
            Loc::Record { .. } | Loc::Region { .. } => None,
        }
    }
}

impl ComputeOrder for CpuPoolDevice<'_> {
    fn quiesce(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn in_flight(&self) -> InFlight {
        InFlight::default()
    }

    /// **Never asked**: the CPU has no arena to move.
    fn settle_copy_jobs(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn copy_now(&mut self, copies: &[CopyOp]) -> Result<(), Self::Error> {
        copy_card(self.kv, copies)
    }

    /// **A commit's changed row reaches its record** (the spill roads' commit): the region whose row
    /// starts at `at` bytes reads it again from the table at its next pass (`KvRecord::refresh`).
    /// The kernels read the record's own copy of the row, so no table of rows is sent anywhere.
    fn send_row(&mut self, table: RowTable, at: usize, _bytes: &[u8]) -> Result<(), Self::Error> {
        match (table, self.kv) {
            (RowTable::Pool, Some(kv)) => {
                kv.note_row_at(at);
                Ok(())
            }
            _ => Err(CpuResidentError::invalid(
                "the CPU's kernels read no table of rows but its pool's",
            )),
        }
    }
}

/// **The cut's in-place default** (ADR-0069 2b-4b-1): a CPU pool has no arena, so a cut has nothing
/// to move or give back; nothing calls it.
impl PoolCut for CpuPoolDevice<'_> {}

/// **The engine's views on the CPU**: nothing runs ahead, nothing is drafted, nothing is moved.
pub(crate) struct CpuEngineViews;

impl EngineHooks for CpuEngineViews {
    fn settle_ahead(&mut self) {}

    fn note_promise(&mut self, _seat: usize, _promised: bool) {}

    fn recover_ring(&mut self) {}
}

impl MoveHolds for CpuEngineViews {
    fn holds_seat(&self, _seat: usize) -> bool {
        false
    }

    fn chain_blocks(&self) -> BTreeSet<u32> {
        BTreeSet::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A block move behind a spill job still landing waits as the contract's whole sentence** (group 39, `OTHER`):
    /// `BUSY`, its record `a step is in flight: a-transfer-in-flight` exactly, which the host matches whole; the CPU's
    /// tier wait (`kv_tier`'s `land`) answers the same refusal.
    ///
    /// **Mutation caught:** the sentence with the job's detail after it.
    #[test]
    fn a_move_behind_a_landing_job_waits_with_the_whole_sentence() {
        use tenta_pool_runtime::BlockMoveOrder;
        let refused = KvMoveOrder::new(false)
            .order_before_block_moves(&[])
            .expect_err("a job is landing");
        assert_eq!(refused.status(), tenta_device::plugin::status::Status::BUSY);
        let mut record = tenta_device::plugin::refusal::DeviceRefusalRecord::new();
        assert!(refused.note_on(&mut record), "a reason of its own");
        assert_eq!(
            (record.last().code, record.last().text()),
            (
                tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
                Some("a step is in flight: a-transfer-in-flight")
            )
        );
        assert!(KvMoveOrder::new(true).order_before_block_moves(&[]).is_ok());
    }

    /// **The key/value arena device answers the same room as the CPU's pool device** (stage 3 of ADR-0069 step 4):
    /// both read the one ledger at the call, through the backend or through the load's account; no account, no figure.
    ///
    /// **Mutation caught:** `KvArenaDevice::room_now` answering `None`.
    #[test]
    fn the_arena_device_reads_the_room_through_its_account() {
        let mut backend = CpuBackend::new();
        let granule = crate::placement::page_bytes().max(1);
        let kv = crate::kv_arena::CpuKvArenas::new(2, 2048, 512, 4).expect("a pool");
        let extent = kv.partial_extent_charge(granule);
        backend.set_physical_room_for_test(Some(Some(64 * extent)));
        let account = backend
            .device_budget()
            .account(8 * extent, granule)
            .expect("an account");
        let through_backend = CpuPoolDevice::new(&backend, Some(&account)).room_now();
        assert!(
            through_backend.is_some(),
            "the backend's ledger says its room"
        );
        assert_eq!(
            KvArenaDevice::new(&kv, Some(&account)).room_now(),
            through_backend,
            "the same room through the account"
        );
        backend.set_physical_room_for_test(Some(Some(0)));
        assert_eq!(
            KvArenaDevice::new(&kv, Some(&account)).room_now(),
            Some(0),
            "read at the call"
        );
        assert_eq!(KvArenaDevice::new(&kv, None).room_now(), None, "no account");
    }

    /// **The give's floor follows the CPU's room where it is less than the account's free bytes** (stage 3 of ADR-0069
    /// step 4, `PoolArena::room_now`): a pool of four backed extents on an account with four more extents' bytes free,
    /// asked to give two extents' bytes. Where the device's room is large the account's free bytes cover the give and
    /// the floor keeps all but the one extent a give always cuts; with the device's room stated at zero, the give
    /// takes back the two extents it asks; where the operating system does not say, the account's free bytes stand.
    ///
    /// **Mutation caught:** `room_now` answering `None` (the give under no room keeps an extent it must give).
    #[test]
    fn the_give_floor_follows_the_cpus_room() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let granule = crate::placement::page_bytes().max(1);
        let kv = crate::kv_arena::CpuKvArenas::new(2, 2048, 512, 4).expect("a pool");
        let extent = kv.partial_extent_charge(granule);
        let account = std::sync::Arc::new(ledger.account(8 * extent, granule).expect("an account"));
        kv.adopt_account(Some(std::sync::Arc::clone(&account)))
            .expect("no extent yet");
        let records: Vec<_> = (0..4)
            .map(|_| kv.record_through(512).expect("a record"))
            .collect();
        assert_eq!(
            (kv.backed_extents(), account.free()),
            (4, 4 * extent),
            "four extents backed, four free"
        );
        let mut backend = CpuBackend::new();
        let floor = |backend: &CpuBackend| {
            let device = CpuPoolDevice::new(backend, Some(&account)).with_kv(&kv);
            kv.with_pool(|pool| pool.give_floor(&device, 2 * extent))
                .flatten()
                .expect("a pool of extents")
        };
        backend.set_physical_room_for_test(Some(Some(64 * extent)));
        assert_eq!(
            floor(&backend),
            3,
            "room for the give: the one extent a give always cuts"
        );
        backend.set_physical_room_for_test(Some(Some(0)));
        assert_eq!(
            floor(&backend),
            2,
            "no room: the give takes back the two extents it asks"
        );
        assert_eq!(
            CpuPoolDevice::new(&backend, Some(&account)).room_now(),
            Some(0),
            "the device's room, read at the call"
        );
        backend.set_physical_room_for_test(Some(None));
        assert_eq!(
            floor(&backend),
            3,
            "no figure: the account's free bytes stand"
        );
        drop(records);
    }

    /// **The caps promise only what the CPU has, and the device answers them**: extents (ADR-0069 step 4), no
    /// host extents, a copy queue, unified, zeroed at the map.
    ///
    /// **Mutation caught:** a cap turned on or off, or the credit moved to a retirement.
    #[test]
    fn the_caps_are_a_device_of_whole_records_in_host_memory() {
        let backend = CpuBackend::new();
        let device = CpuPoolDevice::new(&backend, None);
        let caps = device.caps();
        assert!(caps.extents && !caps.host_extents && caps.copy_queue);
        assert_eq!(
            caps.spill_road,
            Some(tenta_pool_runtime::SpillRoad::CopyQueueJobs)
        );
        assert!(caps.unified && caps.zeroed_at_map);
        assert_eq!(caps.unmap_credit, UnmapCredit::AtUnmap);
        assert!(device.geometry().is_empty());
        assert!(device.account().is_none());
        assert!(device.in_flight().at_rest());
    }

    /// **Every word of extents, copies and rows is refused `INVALID`, never the ordinary `BUSY`**:
    /// a manager that asked one would otherwise wait for room that never comes.
    ///
    /// **Mutation caught:** a word answered `Ok`, or refused as `BUSY`.
    #[test]
    fn a_word_the_cpu_does_not_have_is_refused_and_never_busy() {
        let backend = CpuBackend::new();
        let mut device = CpuPoolDevice::new(&backend, None);
        let refused = [
            device.map_extent(0).err(),
            device.map_host_extent(0).err(),
            device.send_row(RowTable::Pool, 0, &[0]).err(),
            device
                .copy_now(&[CopyOp {
                    dst: Loc::Block {
                        arena: ArenaId(0),
                        block: 0,
                        offset: 0,
                    },
                    src: Loc::Block {
                        arena: ArenaId(0),
                        block: 1,
                        offset: 0,
                    },
                    bytes: 1,
                }])
                .err(),
        ];
        for error in refused {
            let error = error.expect("refused");
            assert!(matches!(
                error.class,
                ResidentClass::Refusal(RefusalClass::Invalid)
            ));
            assert!(!CpuPoolDevice::is_ordinary_busy(&error));
        }
        assert!(device.copy_now(&[]).is_ok());
        assert!(device.quiesce().is_ok());
        assert_eq!(device.retired(), 0);
        assert!(device.pieces(ArenaId(0), 0, 4).is_empty());
        assert!(
            device
                .resolve(Loc::Record {
                    arena: ArenaId(0),
                    slot: 0,
                    offset: 0
                })
                .is_none()
        );
        assert_eq!(device.unmap_extent(0).ok(), Some(false));
    }

    /// **A pool's arenas are a key and a value arena an attention layer, keys first, and a backed
    /// block resolves to its byte offset in its arena**; a block of an extent not backed, past its
    /// block, or a record resolves nowhere.
    ///
    /// **Mutation caught:** the arenas in another order or of another block size, a block resolved
    /// before its extent is backed, a run's pieces not cut at an extent edge.
    #[test]
    fn a_pools_arenas_are_its_layers_keys_then_values_in_blocks() {
        let backend = CpuBackend::new();
        // two layers of 2048 elements (a block of 64 KiB, an extent of 32 blocks: 2 MiB), a window of 512
        // positions (32 blocks, an extent), 2 records
        let block_bytes = 16 * 2048 * 2_u64;
        let kv = crate::kv_arena::CpuKvArenas::new(2, 2048, 512, 2).expect("a pool");
        let device = CpuPoolDevice::new(&backend, None).with_kv(&kv);
        let geometry = device.geometry();
        assert_eq!(
            geometry.iter().map(|arena| arena.kind).collect::<Vec<_>>(),
            [
                tenta_pool_runtime::ArenaKind::Key { layer: 0 },
                tenta_pool_runtime::ArenaKind::Key { layer: 1 },
                tenta_pool_runtime::ArenaKind::Value { layer: 0 },
                tenta_pool_runtime::ArenaKind::Value { layer: 1 },
            ]
        );
        assert!(geometry.iter().all(|arena| arena.block_bytes == block_bytes
            && arena.extent_bytes == crate::kv_arena::CPU_EXTENT_PLANE_BYTES
            && arena.extents == 2
            && arena.host_extents == 0));
        let block = |block| Loc::Block {
            arena: ArenaId(3),
            block,
            offset: 2,
        };
        assert_eq!(device.resolve(block(0)), None, "nothing backed yet");
        let record = kv.record().expect("a record");
        assert_eq!(record.blocks(), (0..32).collect::<Vec<u32>>());
        // arena 3 starts past three arenas of every card block (two extents of 32 blocks)
        assert_eq!(
            device.resolve(block(1)),
            Some(DeviceAddr(3 * 64 * block_bytes + block_bytes + 2))
        );
        assert!(
            geometry
                .iter()
                .enumerate()
                .all(|(arena, at)| at.base == DeviceAddr(arena as u64 * 64 * block_bytes)),
            "each arena its own range of the one address space"
        );
        assert_eq!(
            device.resolve(block(32)),
            None,
            "the second extent is not backed"
        );
        // an offset past the named block's 16 positions reaches a later block of the card (a run's every copy
        // names the run's first block, `tenta_pool_runtime::expand`), and resolves nowhere in an extent not backed
        let later = |offset| Loc::Block {
            arena: ArenaId(0),
            block: 2,
            offset,
        };
        assert_eq!(
            device.resolve(later(block_bytes + 4)),
            Some(DeviceAddr(3 * block_bytes + 4))
        );
        assert_eq!(
            device.resolve(later(29 * block_bytes + 4)),
            Some(DeviceAddr(31 * block_bytes + 4))
        );
        assert_eq!(device.resolve(later(30 * block_bytes)), None);
        assert_eq!(
            device.pieces(ArenaId(0), 0, 32),
            vec![(DeviceAddr(0), 32 * block_bytes)]
        );
        let second = kv.record().expect("a record");
        // the second extent backed: a run that crosses the edge names its later copies from its first block
        assert_eq!(
            device.resolve(later(30 * block_bytes)),
            Some(DeviceAddr(32 * block_bytes))
        );
        assert_eq!(
            device.pieces(ArenaId(0), 30, 4),
            vec![
                (DeviceAddr(30 * block_bytes), 2 * block_bytes),
                (DeviceAddr(32 * block_bytes), 2 * block_bytes)
            ]
        );
        assert!(device.pieces(ArenaId(4), 0, 1).is_empty());
        drop((record, second));
        assert!(device.pieces(ArenaId(0), 0, 1).is_empty());
    }

    /// **`free_now` is the ledger's own room source**: the stated room, whatever is promised, and
    /// the ledger's `room_now` is that less the promises.
    ///
    /// **Mutation caught:** `free_now` answered from another reading, or net of the promises.
    #[test]
    fn free_now_is_the_ledgers_room_source() {
        let mut backend = CpuBackend::new();
        let room = 64 * crate::placement::page_bytes().max(1);
        backend.set_physical_room_for_test(Some(Some(room)));
        // a promise stands, so the room less the promises is a different figure
        let page = crate::placement::page_bytes().max(1);
        backend
            .reserve_memory(crate::memory_budget::ChargeClass::Fixed, 4 * page)
            .expect("a promise the room holds");
        let promised = backend.promised_memory();
        assert!(promised >= 4 * page);
        let mut device = CpuPoolDevice::new(&backend, None);
        assert_eq!(device.free_now(), room);
        assert_eq!(backend.device_budget().room_now(), Some(room - promised));
        backend.set_physical_room_for_test(Some(None));
        assert_eq!(CpuPoolDevice::new(&backend, None).free_now(), u64::MAX);
    }

    /// **A pool refusal keeps its sentence and takes the CPU's class**: room short is the ordinary
    /// `BUSY`, a claim never held and an import are `INVALID`.
    ///
    /// **Mutation caught:** a class swapped, or a sentence dropped.
    #[test]
    fn a_pool_refusal_takes_the_cpus_class_and_keeps_its_sentence() {
        let short = CpuPoolDevice::pool_refusal(PoolRefusal::RoomShort {
            detail: "room short by 4096".to_owned(),
            short: None,
            bytes_short: 4096,
        });
        assert!(CpuPoolDevice::is_ordinary_busy(&short));
        assert_eq!(short.reason, "room short by 4096");
        // a sentence with no memory word still records memory
        let mut record = tenta_device::plugin::refusal::DeviceRefusalRecord::new();
        assert!(short.note_on(&mut record));
        assert_eq!(record.last().code, RefusalReasonRepr::MEMORY);
        let never = CpuPoolDevice::pool_refusal(PoolRefusal::NeverHolds {
            detail: "never".to_owned(),
        });
        assert!(!CpuPoolDevice::is_ordinary_busy(&never));
        assert_eq!(never.reason, "never");
        for import in [
            PoolRefusal::ImportShort {
                blocks: 3,
                bytes_short: 7,
            },
            PoolRefusal::Landing {
                landing: 1,
                blocks: 3,
                bytes_short: 7,
            },
        ] {
            let sentence = import.to_string();
            let error = CpuPoolDevice::pool_refusal(import);
            assert!(!CpuPoolDevice::is_ordinary_busy(&error));
            assert!(error.reason.ends_with(&sentence));
        }
    }

    /// **The constants row states the page, the block, the most bytes of an extent and AMD's spill figures, and
    /// no host store**, and pairs with the caps.
    ///
    /// **Mutation caught:** the extent's bytes not the arena's ceiling, the spill figures dropped beside the spill
    /// road, or the granule not the page.
    #[test]
    fn the_constants_row_is_the_page_and_the_block() {
        let row = cpu_constants(256);
        assert_eq!(row.extents.granule, row.extents.page_bytes);
        assert_eq!(row.extents.block_positions, 16);
        assert_eq!(
            (
                row.extents.extent_bytes,
                row.extents.extents_in_p,
                row.spill.is_some()
            ),
            (crate::kv_arena::CPU_EXTENT_PLANE_BYTES, 0, true)
        );
        assert!(row.store.is_none());
        assert!(tenta_pool_runtime::DeviceRow::new(CPU_CAPS, row).is_ok());
        assert_eq!(row.keep_tail_blocks(), 17);
        let mut views = CpuEngineViews;
        views.settle_ahead();
        views.note_promise(0, true);
        views.recover_ring();
        assert!(!views.holds_seat(0) && views.chain_blocks().is_empty());
    }
}
