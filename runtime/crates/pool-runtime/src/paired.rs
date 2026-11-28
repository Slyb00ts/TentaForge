// =============================================================================
// File: paired.rs
// Description: A device's arenas and its compute order borrowed as one pool device (ADR-0069 slice 2b-4b-1): Paired delegates PoolArena, Resolve and ComputeOrder to the two views it borrows and cuts by the arenas' own cut where they state one (PoolArena::cut_whole) and in place otherwise, for a backend whose arenas and compute queue are two views of the engine's fields (AMD's AmdArenas and AmdCompute).
// Example: pool.give_back_kv_past(&mut Paired::new(&mut arenas, &mut compute), 0, reach, whole)?;
// =============================================================================

//! **Why a pair.** The manager's cut ([`crate::PoolCut`]) asks the arenas (geometry, unmap) and
//! the compute order (wait, copies, rows) of one device. AMD builds the two from disjoint fields of
//! its engine (`AmdArenas` over the key and value arenas, `AmdCompute` over the runner and the block
//! table), so neither is the whole device; [`Paired`] borrows both and is. A device that is one view
//! (NVIDIA's, the CPU's, the Apple GPU's) implements [`crate::PoolCut`] on that view itself.

use crate::caps::DeviceCaps;
use crate::device::{
    ComputeOrder, Cut, CutDone, CutError, DeviceErrors, ExtentsMapped, MapOutcome, PoolArena,
    PoolCut, Resolve, cut_in_place,
};
use crate::place::{ArenaGeometry, ArenaId, CopyOp, DeviceAddr, Loc};
use crate::refusal::PoolRefusal;
use crate::views::{InFlight, RowTable};
use tenta_cache::device_ledger::Account;

/// **A device's arenas and its compute order as one pool device**: every [`PoolArena`] call goes
/// to `arena`, every [`Resolve`] and [`ComputeOrder`] call to `compute`, the errors are the arena's
/// (the two views share one error type), and the cut is the arenas' own where they state one
/// ([`PoolArena::cut_whole`]), [`crate::cut_in_place`] otherwise.
pub struct Paired<'a, A, C> {
    arena: &'a mut A,
    compute: &'a mut C,
}

impl<'a, A, C> Paired<'a, A, C> {
    /// The two views, borrowed for the pair's life; the pair relocates by the arena's own rule
    /// ([`PoolArena::relocates_by`]).
    pub const fn new(arena: &'a mut A, compute: &'a mut C) -> Self {
        Self { arena, compute }
    }
}

impl<A: DeviceErrors, C: DeviceErrors<Error = A::Error>> DeviceErrors for Paired<'_, A, C> {
    type Error = A::Error;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        A::pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        A::is_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        A::torn(error)
    }
}

impl<A: PoolArena, C: DeviceErrors<Error = A::Error>> PoolArena for Paired<'_, A, C> {
    fn caps(&self) -> DeviceCaps {
        self.arena.caps()
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        self.arena.geometry()
    }

    fn account(&self) -> Option<&Account> {
        self.arena.account()
    }

    fn room_now(&self) -> Option<u64> {
        self.arena.room_now()
    }

    fn map_extent(&mut self, index: u32) -> Result<MapOutcome, Self::Error> {
        self.arena.map_extent(index)
    }

    fn map_extents(&mut self, first: u32, count: u32) -> Result<ExtentsMapped, Self::Error> {
        self.arena.map_extents(first, count)
    }

    fn unmap_extent(&mut self, index: u32) -> Result<bool, Self::Error> {
        self.arena.unmap_extent(index)
    }

    fn map_host_extent(&mut self, index: u32) -> Result<bool, Self::Error> {
        self.arena.map_host_extent(index)
    }

    fn retired(&mut self) -> u64 {
        self.arena.retired()
    }

    fn free_now(&mut self) -> u64 {
        self.arena.free_now()
    }

    fn relocates_by(&self) -> crate::RelocationRule {
        self.arena.relocates_by()
    }

    fn cuts_whole(&self) -> bool {
        self.arena.cuts_whole()
    }

    fn cut_whole(&mut self, cut: Cut<'_>) -> Option<Result<CutDone, CutError<Self::Error>>> {
        self.arena.cut_whole(cut)
    }
}
impl<A, C: Resolve> Resolve for Paired<'_, A, C> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.compute.pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.compute.resolve(place)
    }
}

impl<A: DeviceErrors, C: ComputeOrder<Error = A::Error>> ComputeOrder for Paired<'_, A, C> {
    fn quiesce(&mut self) -> Result<(), Self::Error> {
        self.compute.quiesce()
    }

    fn in_flight(&self) -> InFlight {
        self.compute.in_flight()
    }

    fn settle_copy_jobs(&mut self) -> Result<(), Self::Error> {
        self.compute.settle_copy_jobs()
    }

    fn copy_now(&mut self, copies: &[CopyOp]) -> Result<(), Self::Error> {
        self.compute.copy_now(copies)
    }

    fn send_row(&mut self, table: RowTable, at: usize, bytes: &[u8]) -> Result<(), Self::Error> {
        self.compute.send_row(table, at, bytes)
    }
}

/// **The pair's cut is its arenas' own where they state one** ([`PoolArena::cut_whole`]: a device
/// whose arenas move, one re-cut for the whole list), after the re-cut's wait over the pair's
/// compute order where the cut moves or gives anything; the in-place cut otherwise.
impl<A: PoolArena, C: ComputeOrder<Error = A::Error>> PoolCut for Paired<'_, A, C> {
    fn cut_to(&mut self, cut: Cut<'_>) -> Result<CutDone, CutError<Self::Error>> {
        if !self.arena.cuts_whole() {
            return cut_in_place(self, cut);
        }
        let moved = !cut.moves.is_empty();
        if (moved || cut.keep < cut.backed)
            && let Err(error) = crate::seat_pool::recut_wait(self.compute)
        {
            // nothing of the device moved yet: the class is the in-place cut's first wait's
            return Err(if moved {
                CutError::Torn(error)
            } else {
                CutError::Device(error)
            });
        }
        match self.arena.cut_whole(cut) {
            Some(done) => done,
            None => cut_in_place(self, cut),
        }
    }
}
