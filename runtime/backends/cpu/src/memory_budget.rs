// =============================================================================
// File: memory_budget.rs
// Description: The CPU device's one ledger (ADR-0069 step 2a, tenta-cache's DeviceLedger under RoomRule::BeforeMap,
//              its room MemAvailable less the resident reserve), its class accounts with the CPU's scalar charges over
//              them, and the resident budget every model's begin is held to, measured from the operating system
//              (ADR-0016 amendment of 2026-11-17).
// Example: let charged = ledger.request(ChargeClass::Weights, bytes)?; ledger.back(ChargeClass::Weights, charged)?;
// =============================================================================

//! **One ledger, one measured room** (owner decision of 2026-11-17, ADR-0016 amendment of that date; ADR-0069 step 2a).
//! Every byte the CPU device holds is an account of its one [`DeviceLedger`], made with
//! [`DeviceLedger::with_room`] under [`RoomRule::BeforeMap`] over [`CpuRoom`] (`MemAvailable` less the resident
//! reserve): every model family's weights spans, prepared Q8 tiles and Whisper planes are its [`ChargeClass::Weights`]
//! account; the workspaces' parts that are no record of the one byte budget `P` (a seat-mode workspace, a text
//! encoder's scratches, the id-bound tables), the parser's and the retained acknowledgements' bookkeeping its
//! [`ChargeClass::Fixed`] account; the graph class its [`ChargeClass::Graph`] account under the 1 GiB quota; the
//! ordinary memory API its `Ordinary` account of 128 rows of 4 MiB; and every one-budget workspace a `Pool` account of
//! `P`. Every request of every class is held to the device's room less every unbacked promise before it is granted
//! ([`tenta_cache::one_budget::ShortOf::Room`]), so no class ledger bounds the machine: the machine is the bound. A
//! charge is requested at begin, backed (mapped) when its buffers are allocated and refunded (the unbacked part
//! cancelled, then the backed part unmapped) only after they are dropped.

use std::sync::Arc;
#[cfg(test)]
use std::sync::{Mutex, PoisonError};
use tenta_cache::device_ledger::{
    Account, AccountClass, DeviceLedger, OwnerKey, RoomRule, RoomSource,
};
use tenta_cache::one_budget::{Grant, Shortfall};

/// The floor of the operating-system reserve the resident budget leaves: 2 GiB.
pub(crate) const RESIDENT_OS_RESERVE_FLOOR: u64 = 2 << 30;

/// **The resident budget every model's begin is held to, measured** (ADR-0016 amendments of
/// 2026-11-01 and 2026-11-17): `budget = MemAvailable − os_reserve`, `os_reserve =
/// max(vm.min_free_kbytes, MemTotal / 16, 2 GiB)`, every figure read from the operating system at
/// the begin, none configured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResidentBudget {
    pub total: u64,
    pub available: u64,
    pub min_free: u64,
    pub reserve: u64,
    pub budget: u64,
}

impl ResidentBudget {
    /// The budget of the figures read, or `None` when the operating system did not give one of
    /// them (the begin then refuses by name).
    pub(crate) fn measure(
        total: Option<u64>,
        available: Option<u64>,
        min_free: Option<u64>,
    ) -> Option<Self> {
        let (total, available, min_free) = (total?, available?, min_free?);
        let reserve = os_reserve(total, min_free);
        Some(Self {
            total,
            available,
            min_free,
            reserve,
            budget: available.saturating_sub(reserve),
        })
    }
}

/// **The figures every growth is held to** (ADR-0016 amendment of 2026-11-17, the begin's rule): `MemAvailable` and the
/// resident reserve, `None` where the operating system gives no `MemAvailable` or kernel reserve (no check is made then;
/// every begin refuses such a machine by name). A machine that does not give `MemTotal` keeps the 2 GiB floor.
#[must_use]
pub(crate) fn growth_reserve(figures: &crate::placement::PlacementFigures) -> Option<(u64, u64)> {
    let (available, min_free) = (figures.available?, figures.kernel_reserve?);
    Some((available, os_reserve(figures.total.unwrap_or(0), min_free)))
}

/// **The reserve the resident budget leaves the operating system**: `max(vm.min_free_kbytes,
/// MemTotal / 16, 2 GiB)`, the one rule the begin and the placement report's headroom read.
#[must_use]
pub(crate) fn os_reserve(total: u64, min_free: u64) -> u64 {
    min_free.max(total / 16).max(RESIDENT_OS_RESERVE_FLOOR)
}

/// A charge whose page rounding overflows, or a page that is not a power of two: `INVALID` before the ledger is asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InvalidCharge;

impl std::fmt::Display for InvalidCharge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CPU invalid memory charge")
    }
}

/// **A CPU working set priced by the shared model** (ADR-0069 step 7, `tenta_pool_runtime::pricing`): the CPU's entries
/// are already its ledger's charges (each a sum of a seat's or a request's allocations, each charged to the page by
/// [`charge`]), so they are priced under a charge of one byte, the CPU stating its own count of allocations
/// ([`tenta_pool_runtime::WorkingParts::allocations`]) and its seats' states as no part's
/// ([`tenta_pool_runtime::WorkingParts::unattributed`]); the figures are the ones it answered before, byte for byte.
///
/// # Errors
/// A working set past sixty-four bits.
pub(crate) fn priced(
    parts: &tenta_pool_runtime::WorkingParts,
) -> Result<tenta_device::plugin::repr::WorkingSetRepr, crate::encoder_load::CpuResidentError> {
    tenta_pool_runtime::price(
        parts,
        tenta_pool_runtime::AllocationCharge {
            page: 1,
            granule: 1,
        },
    )
    .map_err(|past| crate::encoder_load::CpuResidentError::invalid(past.to_string()))
}

pub(crate) fn charge(bytes: u64, page: u64) -> Result<u64, InvalidCharge> {
    if page == 0 || !page.is_power_of_two() {
        return Err(InvalidCharge);
    }
    bytes
        .checked_add(page - 1)
        .map(|n| n / page)
        .and_then(|n| n.checked_mul(page))
        .ok_or(InvalidCharge)
}

/// **The CPU device's live room** ([`RoomSource`]): `MemAvailable` less the resident reserve
/// ([`growth_reserve`]), read at every decision. Where the operating system does not say, it bounds nothing
/// (`u64::MAX`): no growth was checked there before, and every model's begin refuses such a machine by name. A
/// test states the operating system's figures or the room itself in place of the machine's.
#[derive(Debug, Default)]
pub(crate) struct CpuRoom {
    #[cfg(test)]
    stated: Mutex<Stated>,
}

/// Tests: the figures and the room a test states (`None` the machine's own).
#[cfg(test)]
#[derive(Debug, Default)]
struct Stated {
    figures: Option<crate::placement::PlacementFigures>,
    room: Option<Option<u64>>,
}

impl CpuRoom {
    /// **The operating system's figures as this device reads them now**: [`crate::placement::PlacementFigures::read`],
    /// or in a test the figures it stated.
    pub(crate) fn figures(&self) -> crate::placement::PlacementFigures {
        #[cfg(test)]
        if let Some(stated) = self
            .stated
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .figures
        {
            return stated;
        }
        crate::placement::PlacementFigures::read()
    }

    /// `MemAvailable` less the resident reserve, `None` where the operating system does not say.
    pub(crate) fn physical(&self) -> Option<u64> {
        #[cfg(test)]
        if let Some(stated) = self
            .stated
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .room
        {
            return stated;
        }
        growth_reserve(&self.figures())
            .map(|(available, reserve)| available.saturating_sub(reserve))
    }

    /// Tests: the operating system's figures as a test states them (`None` the machine's own).
    #[cfg(test)]
    pub(crate) fn state_figures(&self, figures: Option<crate::placement::PlacementFigures>) {
        self.stated
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .figures = figures;
    }

    /// Tests: the room as a test states it: `Some(Some(room))` a room, `Some(None)` an operating system that does not
    /// say, `None` the machine's own.
    #[cfg(test)]
    pub(crate) fn state_room(&self, room: Option<Option<u64>>) {
        self.stated
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .room = room;
    }
}

impl RoomSource for CpuRoom {
    fn free_now(&self) -> u64 {
        self.physical().unwrap_or(u64::MAX)
    }
}

/// **The class a CPU charge is an account of** (the `Ordinary` and `Pool` accounts hold grants of their own).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChargeClass {
    /// A model's charge: its weights and constants spans, its bookkeeping promise and what the seal backs against it,
    /// its prepared Q8 tiles and Whisper's 8-bit planes.
    Weights,
    /// The workspace parts that are no record of `P` (a seat-mode workspace and its seats, a text encoder's scratches,
    /// the id-bound tables, a voice's working set), the parser's promise, the encode's staged rows and the retained
    /// acknowledgements' pages.
    Fixed,
    /// The graph class under its quota ([`crate::graph::CPU_GRAPH_MEMORY_BYTES`]).
    Graph,
}

impl ChargeClass {
    const fn index(self) -> usize {
        match self {
            Self::Weights => 0,
            Self::Fixed => 1,
            Self::Graph => 2,
        }
    }
}

/// The ordinary memory API's live rows and its largest allocation ([`crate::executor::CPU_MAX_ALLOCATION_BYTES`]).
const ORDINARY_ROWS: u32 = 128;

/// **The CPU device's one ledger** and its class accounts. A class account's charges are scalars the records name
/// (`model_reserved`, `workspace_reserved`, a graph load's spans): each class keeps its granted, unbacked bytes as
/// grants, which a backing maps and a refund cancels in part ([`Grant::split`]), so every byte is requested, mapped,
/// cancelled and unmapped on the ledger itself. The accounts' granule is one byte: every CPU charge is page charged
/// ([`charge`]) before it is asked, exactly as before.
#[derive(Debug)]
pub(crate) struct CpuLedger {
    ledger: DeviceLedger,
    room: Arc<CpuRoom>,
    classes: [Account; 3],
    /// Each class's granted bytes not yet mapped or cancelled, as grants.
    unbacked: [Vec<Grant>; 3],
    unbacked_bytes: [u64; 3],
    ordinary: Account,
}

/// The owner every CPU class account names: the device itself (its records name the models).
const DEVICE_OWNER: OwnerKey = OwnerKey(0);

impl CpuLedger {
    /// The device's ledger under its room, with its four class accounts.
    pub(crate) fn new() -> Self {
        let room = Arc::new(CpuRoom::default());
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, room.clone());
        let open = |class| {
            ledger
                .open(DEVICE_OWNER, class, 1)
                .unwrap_or_else(|_| unreachable!("a class account never mismatches"))
        };
        let classes = [
            open(AccountClass::Weights),
            open(AccountClass::Fixed),
            open(AccountClass::Graph {
                cap: crate::graph::CPU_GRAPH_MEMORY_BYTES,
            }),
        ];
        let ordinary = open(AccountClass::Ordinary {
            rows: ORDINARY_ROWS,
            most: crate::executor::CPU_MAX_ALLOCATION_BYTES,
        });
        Self {
            ledger,
            room,
            classes,
            unbacked: [Vec::new(), Vec::new(), Vec::new()],
            unbacked_bytes: [0; 3],
            ordinary,
        }
    }

    /// The device's ledger (every one-budget workspace opens its `Pool` account of it).
    pub(crate) const fn device(&self) -> &DeviceLedger {
        &self.ledger
    }

    /// The device's room source.
    pub(crate) fn room(&self) -> &CpuRoom {
        &self.room
    }

    /// **Requests `cost` page-charged bytes of `class`**, held to the class's bounds and the device's room.
    pub(crate) fn request(&mut self, class: ChargeClass, cost: u64) -> Result<u64, Shortfall> {
        // nothing asked is nothing granted: no grant is kept
        if cost == 0 {
            return Ok(0);
        }
        let index = class.index();
        let grant = self.classes[index].request(cost)?;
        let bytes = grant.bytes();
        self.unbacked_bytes[index] += bytes;
        self.unbacked[index].push(grant);
        Ok(bytes)
    }

    /// Takes `bytes` of `class`'s unbacked grants as one list of grants (`None`, nothing taken, past what it holds).
    fn take(&mut self, class: ChargeClass, bytes: u64) -> Option<Vec<Grant>> {
        let index = class.index();
        if bytes > self.unbacked_bytes[index] {
            return None;
        }
        let mut taken = Vec::new();
        let mut left = bytes;
        while left > 0 {
            let last = self.unbacked[index].last_mut()?;
            if last.bytes() <= left {
                left -= last.bytes();
                taken.push(self.unbacked[index].pop()?);
            } else {
                taken.push(last.split(left)?);
                left = 0;
            }
        }
        self.unbacked_bytes[index] -= bytes;
        Some(taken)
    }

    /// **`bytes` of `class`'s granted bytes are backed** (mapped). `Err` with nothing changed past what it has granted.
    pub(crate) fn back(&mut self, class: ChargeClass, bytes: u64) -> Result<(), InvalidCharge> {
        let taken = self.take(class, bytes).ok_or(InvalidCharge)?;
        for grant in taken {
            self.classes[class.index()].mapped(grant);
        }
        Ok(())
    }

    /// **Gives back `reserved` bytes of `class`, `backed` of them backed** (after their buffers are dropped, or with
    /// zero backing for a rolled-back promise): the unbacked part is cancelled first, then the backed part unmapped.
    /// `Err` with nothing changed for a refund past what the class holds.
    pub(crate) fn refund(
        &mut self,
        class: ChargeClass,
        reserved: u64,
        backed: u64,
    ) -> Result<(), InvalidCharge> {
        let index = class.index();
        let unbacked = reserved.checked_sub(backed).ok_or(InvalidCharge)?;
        if unbacked > self.unbacked_bytes[index] || backed > self.classes[index].own_mapped() {
            return Err(InvalidCharge);
        }
        let taken = self.take(class, unbacked).ok_or(InvalidCharge)?;
        for grant in taken {
            self.classes[index].cancelled(grant);
        }
        if backed > 0 {
            self.classes[index].unmapped(backed);
        }
        Ok(())
    }

    /// `class`'s granted bytes not yet backed.
    pub(crate) const fn unbacked(&self, class: ChargeClass) -> u64 {
        self.unbacked_bytes[class.index()]
    }

    /// **One ordinary allocation of `cost` page-charged bytes**, a row of the ordinary memory API.
    pub(crate) fn request_ordinary(&self, cost: u64) -> Result<Grant, Shortfall> {
        self.ordinary.request(cost)
    }

    /// The ordinary allocation is made.
    pub(crate) fn map_ordinary(&self, grant: Grant) {
        self.ordinary.mapped(grant);
    }

    /// The ordinary allocation was not made.
    pub(crate) fn cancel_ordinary(&self, grant: Grant) {
        self.ordinary.cancelled(grant);
    }

    /// One ordinary allocation of `charge` bytes is dropped: its bytes and its row go back.
    pub(crate) fn unmap_ordinary(&self, charge: u64) {
        self.ordinary.unmapped(charge);
    }

    /// Bytes the graph class holds, reserved, backed or held ahead.
    pub(crate) fn graph_held(&self) -> u64 {
        let graph = &self.classes[ChargeClass::Graph.index()];
        graph.own_mapped().saturating_add(graph.promised())
    }

    /// What the graph class's quota still admits.
    pub(crate) fn graph_free(&self) -> u64 {
        self.classes[ChargeClass::Graph.index()].free()
    }

    /// Every unbacked promise of the device: every class's and the one budget's pending grants and holds ahead.
    pub(crate) fn promised(&self) -> u64 {
        self.ledger.promised()
    }

    /// Every byte the device holds, backed or promised (group 18's figure).
    pub(crate) fn held(&self) -> u64 {
        self.ledger.backed().saturating_add(self.ledger.promised())
    }

    /// Every byte the device holds backed.
    pub(crate) fn backed(&self) -> u64 {
        self.ledger.backed()
    }

    /// **The device's room now** ([`DeviceLedger::room_now`]): its live room less every unbacked promise.
    pub(crate) fn room_now(&self) -> u64 {
        self.ledger.room_now().unwrap_or(0)
    }

    /// **The device's room now where the operating system says it** ([`Self::room_now`], read at the call), `None`
    /// where it does not (the account's free bytes are then the whole truth).
    pub(crate) fn said_room_now(&self) -> Option<u64> {
        self.room.physical()?;
        self.ledger.room_now()
    }

    /// **The device's room once `freed` bytes of its unbacked promises are given back**: the live room less the other
    /// promises (unbounded where the operating system does not say).
    pub(crate) fn room_beside(&self, freed: u64) -> u64 {
        self.room
            .free_now()
            .saturating_sub(self.promised().saturating_sub(freed))
    }

    /// **What the device can still give the one byte budget** (the figure a refused seat's shrink and its recovery are
    /// told, which `P_effective`'s ceiling adds to what `P` has mapped and granted): the live room less every unbacked
    /// promise but the one budget's holds ahead (`P_effective` keeps them for their accounts as free bytes, so a hold
    /// the figure took off would be taken twice) and `refused` bytes of a grant being told refused (no promise any
    /// more): the ledger's own figure, `DeviceLedger::room_for_the_budget`. Every other promise, `P`'s pending grants among them (a seat's unbacked part), is the device's still to
    /// give, so it is off the figure once and added back once by the ceiling. `None` where the operating system does not
    /// say.
    pub(crate) fn pool_room(&self, refused: u64) -> Option<u64> {
        // no figure where the operating system gives none; else the ledger's own
        self.room.physical()?;
        self.ledger.room_for_the_budget(refused)
    }

    /// Whether every unbacked promise still has its room: `false` where the device's room fell under them.
    pub(crate) fn promises_fit(&self) -> bool {
        self.room
            .physical()
            .is_none_or(|physical| self.promised() <= physical)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_cache::one_budget::ShortOf;

    /// **A stated room's page frontier, overflow, refunds and promises are exact**: a room stated for a machine that
    /// short, one page below it is granted, one byte past is refused by the room, an overflowing charge is invalid
    /// before the ledger is asked, and no refund goes past what a class holds; a backed byte leaves the promises.
    ///
    /// **Mutation caught:** a refund that cancels before it checks (the over-refund takes bytes), promises left out of
    /// the room, a promise check that reads the room without the promises (`promises_fit` true under them), or a
    /// zero-byte request that keeps a grant.
    #[test]
    fn a_stated_rooms_page_frontier_overflow_refunds_and_promises_are_exact() {
        let room = 4_u64 << 30;
        let page = 4096;
        let mut ledger = CpuLedger::new();
        ledger.room().state_room(Some(Some(room)));
        let first = ledger
            .request(
                ChargeClass::Weights,
                charge(room - page, page).expect("a charge"),
            )
            .expect("below");
        ledger.back(ChargeClass::Weights, first).expect("backed");
        // backed bytes are out of `MemAvailable`: the stated room is what is left
        ledger.room().state_room(Some(Some(page)));
        assert_eq!(ledger.room_now(), page);
        let short = ledger
            .request(
                ChargeClass::Fixed,
                charge(page + 1, page).expect("a charge"),
            )
            .expect_err("past the room");
        assert_eq!(short.why, ShortOf::Room);
        assert_eq!(ledger.room_now(), page, "nothing taken");
        let last = ledger
            .request(ChargeClass::Fixed, page)
            .expect("final page");
        assert_eq!((ledger.room_now(), ledger.promised()), (0, page));
        assert!(ledger.promises_fit());
        // the machine fell a byte under its promises: they no longer fit, though nothing more was asked
        ledger.room().state_room(Some(Some(page - 1)));
        assert!(!ledger.promises_fit());
        ledger.room().state_room(Some(Some(page)));
        assert_eq!(
            ledger.request(ChargeClass::Fixed, page).map_err(|s| s.why),
            Err(ShortOf::Room)
        );
        assert_eq!(charge(u64::MAX, page), Err(InvalidCharge));
        assert_eq!(charge(17, 0), Err(InvalidCharge));
        assert_eq!(
            ledger.refund(ChargeClass::Fixed, last, first),
            Err(InvalidCharge)
        );
        assert_eq!(
            ledger.refund(ChargeClass::Weights, page, 0),
            Err(InvalidCharge),
            "the weights class holds no unbacked byte"
        );
        ledger
            .refund(ChargeClass::Fixed, last, 0)
            .expect("unbacked rollback");
        ledger
            .refund(ChargeClass::Weights, first, first)
            .expect("backing dropped");
        assert_eq!((ledger.held(), ledger.promised()), (0, 0));
        assert_eq!(ledger.refund(ChargeClass::Fixed, 1, 0), Err(InvalidCharge));
        let promise = ledger.request(ChargeClass::Fixed, page).expect("promise");
        assert_eq!(
            ledger.refund(ChargeClass::Fixed, promise, promise),
            Err(InvalidCharge)
        );
        assert_eq!(ledger.promised(), promise);
        ledger
            .refund(ChargeClass::Fixed, promise, 0)
            .expect("rollback without backing");
        // nothing asked is nothing granted, and keeps no grant
        assert_eq!(ledger.request(ChargeClass::Fixed, 0), Ok(0));
        assert!(ledger.unbacked[ChargeClass::Fixed.index()].is_empty());
        ledger.room().state_room(Some(Some(page)));
        let partly = ledger
            .request(ChargeClass::Fixed, 3 * page)
            .expect_err("past");
        assert_eq!(
            (partly.why, partly.asked, partly.free),
            (ShortOf::Room, 3 * page, page)
        );
        assert_eq!(ledger.promised(), 0, "nothing taken");
    }

    /// **The figure the CPU tells its budget is the ledger's own** (`pool_room` over every pool account's hold ahead is
    /// `DeviceLedger::room_for_the_budget`): the room less every promise but the pools' holds, with a pool hold, a
    /// pending pool grant and a fixed promise standing.
    ///
    /// **Mutation caught:** the holds taken off the figure, or a class's promise left in.
    #[test]
    fn the_budgets_room_is_the_ledgers_figure() {
        let page = crate::placement::page_bytes().max(1);
        let mut ledger = CpuLedger::new();
        ledger.room().state_room(Some(Some(64 * page)));
        let pool = ledger.device().account(1024 * page, page).expect("pool");
        pool.hold_ahead(8 * page).expect("held");
        let pending = pool.request(3 * page).expect("drawn from the hold");
        ledger
            .request(ChargeClass::Fixed, 5 * page)
            .expect("a fixed promise");
        assert_eq!(pool.held_ahead(), 5 * page);
        // 64 of room, less the pool's pending 3 and the fixed 5; the pool's hold of 5 stays
        assert_eq!(ledger.pool_room(0), Some(56 * page));
        assert_eq!(ledger.pool_room(0), ledger.device().room_for_the_budget(0));
        assert_eq!(ledger.device().room_now(), Some(51 * page));
        // a grant being told refused comes back on the figure
        assert_eq!(ledger.pool_room(3 * page), Some(59 * page));
        pool.cancelled(pending);
        // no figure where the operating system gives none
        ledger.room().state_room(Some(None));
        assert_eq!(ledger.pool_room(0), None);
    }

    /// **The resident budget is `MemAvailable − max(min_free, MemTotal / 16, 2 GiB)`, and the device's one ledger
    /// has no bound of its own** (ADR-0016 amendments of 2026-11-01 and 2026-11-17): on a 64 GiB machine with 55 GiB
    /// available the reserve is 4 GiB; on a small machine the 2 GiB floor; a kernel reserve past both is the kernel's;
    /// a figure the operating system did not give is no budget at all. The ledger reserves past the 4 GiB the
    /// encoders, Whisper, the tower and the voice were once held to: only its room bounds it, and where the operating
    /// system does not say, nothing does.
    ///
    /// **Mutation caught:** a reserve that drops one of its three terms, a budget read off the total instead of the
    /// available figure, a ledger that kept a bound of its own, or one whose overflowing request is taken (wrapped).
    #[test]
    fn the_resident_budget_is_measured_and_the_ledger_has_no_bound_of_its_own() {
        let gib = 1_u64 << 30;
        let big = ResidentBudget::measure(Some(64 * gib), Some(55 * gib), Some(67 << 20))
            .expect("measured");
        assert_eq!(big.reserve, 4 * gib);
        assert_eq!(big.budget, 51 * gib);
        let small = ResidentBudget::measure(Some(16 * gib), Some(10 * gib), Some(45 << 20))
            .expect("measured");
        assert_eq!(small.reserve, 2 * gib);
        assert_eq!(small.budget, 8 * gib);
        let kernel = ResidentBudget::measure(Some(16 * gib), Some(10 * gib), Some(3 * gib))
            .expect("measured");
        assert_eq!(kernel.reserve, 3 * gib);
        assert_eq!(os_reserve(16 * gib, 3 * gib), kernel.reserve);
        let starved =
            ResidentBudget::measure(Some(16 * gib), Some(gib), Some(1 << 20)).expect("measured");
        assert_eq!(starved.budget, 0);
        assert!(ResidentBudget::measure(None, Some(gib), Some(1)).is_none());
        assert!(ResidentBudget::measure(Some(gib), None, Some(1)).is_none());
        assert!(ResidentBudget::measure(Some(gib), Some(gib), None).is_none());
        let mut ledger = CpuLedger::new();
        ledger.room().state_room(Some(None));
        let charged = ledger
            .request(ChargeClass::Weights, 17 * gib)
            .expect("past 4 GiB");
        assert_eq!(ledger.held(), charged);
        ledger.back(ChargeClass::Weights, charged).expect("backed");
        let more = ledger
            .request(ChargeClass::Fixed, 5 * gib)
            .expect("past 4 GiB again");
        ledger
            .refund(ChargeClass::Fixed, more, 0)
            .expect("refunded");
        ledger
            .refund(ChargeClass::Weights, charged, charged)
            .expect("refunded");
        assert_eq!(ledger.held(), 0);
        // only a charge past what the ledger counts is refused there: `overflow`, with nothing taken
        let promise = ledger
            .request(ChargeClass::Fixed, 5 * gib)
            .expect("a promise");
        let overflow = ledger
            .request(ChargeClass::Fixed, u64::MAX - gib)
            .expect_err("past what the ledger counts");
        assert_eq!(overflow.why, ShortOf::Overflow);
        assert_eq!(ledger.held(), promise, "nothing taken");
        ledger
            .refund(ChargeClass::Fixed, promise, 0)
            .expect("refunded");
        assert_eq!(ledger.held(), 0);
    }
}
