// =============================================================================
// File: pool_view.rs
// Description: The Apple GPU as a device of the shared pool manager (ADR-0069 slices A1 to A2-3): the traits of
//              `tenta-pool-runtime` over an engine's attention caches and its seat pool, and the pool's growth
//              through the shared backing (`back_kv`) over them.
// Example: let mapped = AppleArenas::new(&mut engine, &device).map_extents(4, 2)?;
// =============================================================================

//! **The pool grows through it** (A2-3 of `evidence/TF-P02-104/adr0069-apple-adoption-plan-20261120.md`): the table
//! hands out only the blocks the cache buffers hold (the shared pool's extents), a promise backs what it lacks
//! ([`reserve_backed`]) and a pass what it maps ([`back_for`]) through `tenta_pool_runtime::back_kv` over this view
//! ([`back_pool`]), the shared pool lent out of the engine's seat pool for the call. The trims still go the engines'
//! own way until A2-4.
//!
//! **What an arena is here.** One shared-storage buffer a cached attention layer's keys, one its values, each over the
//! start of a range reserved for the whole pool. A pass that binds a buffer commits all of it, so the pool is never bound
//! past what the budget paid for: **a map makes every arena's buffer anew**, a longer one over the same pages, and nothing
//! is copied ([`crate::seats::recut_set`]). Pages are not given back in place (no advice returns one, the arena probe of
//! 2026-11-20, and a mapping laid over the end returned a third of it,
//! `evidence/TF-P02-142/apple-pool-growth-20261225.md`): **an unmap builds smaller buffers beside the old ones**, what
//! lives copied, the old ones dropped, as a map does on a device that does not grow a buffer in place. An extent is
//! [`EXTENT_BLOCKS`] blocks, the multiple the pool's own growth is cut in.
//!
//! **What today's traits cannot say about this device**, and what the view answers instead (the asks of the
//! adoption plan's section 2.5; each answer below is an approximation until its ask lands):
//!
//! - **Arenas move** (ask 1). A map or an unmap replaces every arena's buffer. The traits have no word for it, so
//!   the view states the rule in its own contract: **an address a [`Resolve`] call answered is an offset into the
//!   arena's buffer of the moment and expires at the next map, unmap or re-cut**; [`ArenaGeometry::base`] is
//!   `DeviceAddr(0)` for every arena, so two arenas' addresses are not one address space. A manager that kept an
//!   address across a map, or compared addresses of two arenas, would be wrong here and the traits would not tell
//!   it.
//! - **A range is all or none** (ask 1). [`PoolArena::map_extents`] re-cuts once for the whole range; a refusal
//!   leaves every arena's buffer as it was, so [`ExtentsMapped::held`] is zero and `reached` the range's first,
//!   where the trait's sentence ("the arenas before the short one keep what this call mapped") describes extents
//!   mapped in place. The short arena named is always arena zero: the budget is asked for every arena at once.
//!   A refusal for the device's room still lowers the budget's `P_effective`, as every refused map does.
//! - **An unmap needs room and copies** (ask 1). A cut downward makes the smaller buffers beside the old ones,
//!   so it is held to the device's room for that transient and can be refused `BUSY` (and lower `P_effective`),
//!   where an unmap in place needs nothing; and [`PoolArena::unmap_extent`] asked once an extent re-cuts every
//!   arena once an extent. A manager that gives back several extents wants one call for the range, and must
//!   expect a give-back to fail under the very pressure that asked for it.
//! - **A cut copies a moved block once** (ask 2, answered by 2b-4b-1's [`PoolCut::cut_to`]): the view's override
//!   cuts every arena once for the extents kept and copies each moved block from the old buffers into the new ones
//!   ([`ArenaHost::recut_moving`]), as the engines' own trim does; where nothing is given back, or the smaller buffers
//!   cannot be made beside the old ones, the moves are made inside the buffers of the moment and nothing is given.
//! - **Growth ahead of the ask** (ask 3, answered by `ExtentsMapped::mapped_to`). A growth makes every
//!   buffer resident anew, so the view cuts a quarter past what is cut, a whole 256 blocks, within what the budget backs
//!   ([`SeatPool::growth_margin`]), and answers the extents past the range as `mapped_to`; the shared pool keeps them
//!   as its `ahead`.
//! - **A spill road only with a disk store** (ask 4, ADR-0069 B3). [`DeviceCaps::spill_road`] is the copy queue's
//!   jobs on a pool given the key/value disk tier (`crate::pool_spill`), `None` otherwise. **Every replacement of an
//!   arena's buffer goes through [`replace_ordered`]** (its jobs run to their end first, the queue's places swapped to
//!   the new buffers after), and every move inside them through [`order_behind_jobs`].
//! - **A room refusal has lost its figures** (ask 7). [`PoolRefusal::RoomShort`] carries a sentence, and this
//!   backend's two refusals for it ([`AppleRefusal::BudgetShort`], [`AppleRefusal::PoolShrunk`]) are worded from
//!   figures; [`DeviceErrors::pool_refusal`] answers `BudgetShort` with zeros for it.
//! - **A shortfall is rebuilt from the refusal** ([`MapOutcome::NeedsRoom`]): the engines answer a refusal, not
//!   the ledger's `Shortfall`, so the view states `asked` and `free` from the refusal's figures and `why` as the
//!   budget's for `BudgetShort` and the room's for `PoolShrunk`. A shortfall of the account's cap crosses as
//!   `BudgetShort` too, so the manager's rule gives the records back once for it before it gives up, where a cap
//!   is short at once.
//! - **Quiesce waits nothing.** Every pass of an engine is complete when its word returns; the one step that
//!   runs on a worker (group 35) is the executor's, above the engine, and the executor holds the engine while it
//!   runs. A view built over an engine therefore has nothing to wait for; the executor's own view (A8) will.

// the cut (`PoolCut::cut_to`), the copies and the resolution are reached from the tests until A2-4 gives the trims
// to the shared manager
#![allow(dead_code)]

use crate::device::{MetalBuffer, MetalDevice};
use crate::error::MetalError;
use crate::refusal::{AppleRefusal, AppleResult};
use crate::seats::SeatPool;
use tenta_cache::device_ledger::Account;
use tenta_cache::one_budget::{ShortOf, Shortfall};
use tenta_pool_runtime::{
    ArenaGeometry, ArenaId, ArenaKind, BlockMove, ComputeOrder, CopyOp, Cut, CutDone, CutError,
    DeviceAddr, DeviceCaps, DeviceErrors, ExtentsMapped, InFlight, Loc, MapOutcome, PoolArena,
    PoolCut, PoolRefusal, Resolve, RowTable, Short, UnmapCredit,
};

/// **The blocks of one extent**: the pool's ([`crate::seats::EXTENT_BLOCKS`]).
pub(crate) use crate::seats::EXTENT_BLOCKS;

/// **What an engine lends the view**: its pool, its cache buffers in arena order, and its own re-cut.
pub(crate) trait ArenaHost {
    fn pool(&self) -> &SeatPool;
    fn pool_mut(&mut self) -> &mut SeatPool;
    /// Every cache buffer with what it holds, keys then values a cached layer: an arena's id is its index here.
    fn arenas(&self) -> Vec<(ArenaKind, &MetalBuffer)>;
    /// The same buffers, to write.
    fn arenas_mut(&mut self) -> Vec<&mut MetalBuffer>;
    /// **The engine's own replacement of every arena's buffer for `blocks` blocks**, larger or smaller, keeping what
    /// lives below it and charging or crediting the pool's account; refused with nothing changed where the budget or
    /// the device cannot. **Reached only through [`Self::recut`]**, which orders it behind the card's jobs and swaps
    /// the copy queue's places after it ([`replace_ordered`]); no other caller replaces an arena's buffer.
    fn replace_arenas(&mut self, device: &MetalDevice, blocks: usize) -> AppleResult<()>;
    /// **[`Self::replace_arenas`] with `moves` `(from, to)` made in the same replacement**: each moved block's bytes
    /// copied once, from its place in the old buffers into its place in the new ones (the shared manager's cut, A2).
    /// The pool's map already names the targets. Reached only through [`Self::recut_moving`].
    fn replace_arenas_moving(
        &mut self,
        device: &MetalDevice,
        blocks: usize,
        moves: &[(u32, u32)],
    ) -> AppleResult<()>;
    /// **Cuts every arena for `blocks` blocks** ([`Self::replace_arenas`]), ordered behind every job of the card's
    /// queue that touches the arenas and with the queue's places swapped to the new buffers after
    /// ([`replace_ordered`]): the one road by which an arena's buffer is replaced.
    fn recut(&mut self, device: &MetalDevice, blocks: usize) -> AppleResult<()> {
        replace_ordered(self, |host| host.replace_arenas(device, blocks))
    }
    /// **[`Self::recut`] with `moves` made in the same re-cut** ([`Self::replace_arenas_moving`], ordered the same).
    fn recut_moving(
        &mut self,
        device: &MetalDevice,
        blocks: usize,
        moves: &[(u32, u32)],
    ) -> AppleResult<()> {
        replace_ordered(self, |host| {
            host.replace_arenas_moving(device, blocks, moves)
        })
    }
    /// Whether a seat has a verify nobody committed.
    fn pending_verify(&self) -> bool;
    /// **Gives the spare records back to the budget** (a hybrid's unheld states and checkpoints): the shared
    /// backing's one give-back between two tries of a map the budget refused. Nothing where the engine keeps none.
    fn give_back_spare_records(&mut self) -> AppleResult<()> {
        Ok(())
    }
    /// **The record bytes the promised seats (and `region`) still want** beside the blocks (A2-5: a growth leaves them
    /// room, `tenta_pool_runtime::back_kv_past_records`), `optional` counting the drafting records; nothing where the
    /// engine takes no record of the budget.
    fn records_still_wanted(&self, _region: Option<usize>, _optional: bool) -> u64 {
        0
    }
    /// The bytes of the records charged and held by no seat, which a give-back frees.
    fn spare_record_bytes(&self) -> u64 {
        0
    }
}

/// **Every arena's whole range in the pool's address space** (each arena its own span, `crate::pool_copies::arena_base`).
pub(crate) fn whole_ranges<H: ArenaHost + ?Sized>(host: &H) -> Vec<(DeviceAddr, DeviceAddr)> {
    host.arenas()
        .into_iter()
        .enumerate()
        .map(|(place, (_, buffer))| {
            let base = crate::pool_copies::arena_base(place);
            (
                DeviceAddr(base),
                DeviceAddr(base + buffer.byte_len() as u64),
            )
        })
        .collect()
}

/// **Orders a re-cut, a map, an unmap or an in-place move of `host`'s arenas behind every job touching them**
/// (`CardJobs::order_before_block_moves` over every arena's whole range): a copy of the card's queue resolved an
/// address in the buffers of the moment, so none may run across their replacement or a move inside them. Nothing
/// where no job is pending.
pub(crate) fn order_behind_jobs<H: ArenaHost + ?Sized>(host: &mut H) -> AppleResult<()> {
    let touched = whole_ranges(host);
    host.pool_mut().jobs_mut().order_before(&touched)
}

/// **The one road by which an arena's buffer is replaced** ([`ArenaHost::recut`], [`ArenaHost::recut_moving`]): first
/// every job of the card's queue touching the arenas' whole ranges runs to its end ([`order_behind_jobs`]), then
/// `replace` makes the new buffers, then the copy queue's places are swapped to the buffers of the moment, whether the
/// replacement was made or refused (a refusal leaves the old buffers, which the swap names again). A queue lost under a
/// job refuses the replacement before anything changes.
pub(crate) fn replace_ordered<H: ArenaHost + ?Sized>(
    host: &mut H,
    replace: impl FnOnce(&mut H) -> AppleResult<()>,
) -> AppleResult<()> {
    order_behind_jobs(host)?;
    let replaced = replace(host);
    crate::pool_spill::swap_places(host.pool().jobs(), &host.arenas());
    replaced
}

/// **An engine's arenas as the shared manager's device.**
pub(crate) struct AppleArenas<'a, H> {
    host: &'a mut H,
    device: &'a MetalDevice,
}

impl<'a, H: ArenaHost> AppleArenas<'a, H> {
    pub(crate) const fn new(host: &'a mut H, device: &'a MetalDevice) -> Self {
        Self { host, device }
    }

    /// The engine the view is over.
    pub(crate) const fn host(&self) -> &H {
        self.host
    }

    /// The engine the view is over, to change.
    pub(crate) const fn host_mut(&mut self) -> &mut H {
        self.host
    }

    /// The bytes of one block of `arena`, `None` for an arena this pool has not.
    fn block_bytes(&self, arena: ArenaId) -> Option<u64> {
        let paging = self.host.pool().paging();
        let (kind, _) = self.host.arenas().into_iter().nth(arena.0 as usize)?;
        match kind {
            ArenaKind::Key { .. } => Some(paging.key_block_bytes() as u64),
            ArenaKind::Value { .. } => Some(paging.value_block_bytes() as u64),
            ArenaKind::Records | ArenaKind::RingBank => None,
        }
    }

    /// The byte range `bytes` long at `place` in its arena's buffer of the moment.
    fn span(&self, place: Loc, bytes: u64) -> AppleResult<(usize, std::ops::Range<usize>)> {
        let Loc::Block { arena, .. } = place else {
            return Err(AppleRefusal::OutOfRange);
        };
        // an offset into the arena's buffer: the address less the arena's base
        let start = self.resolve(place).ok_or(AppleRefusal::OutOfRange)?.0
            - crate::pool_copies::arena_base(arena.0 as usize);
        let end = start.checked_add(bytes).ok_or(AppleRefusal::OutOfRange)?;
        let range = usize::try_from(start).map_err(|_| AppleRefusal::OutOfRange)?
            ..usize::try_from(end).map_err(|_| AppleRefusal::OutOfRange)?;
        Ok((arena.0 as usize, range))
    }
}

/// **What a refused re-cut was short of**, from the refusal's own figures (the module's note on shortfalls).
fn short_of(refusal: &AppleRefusal) -> Option<Shortfall> {
    match refusal {
        AppleRefusal::BudgetShort { asked, free } => Some(Shortfall {
            asked: *asked,
            free: *free,
            why: ShortOf::Budget,
        }),
        AppleRefusal::PoolShrunk { asked, .. } => Some(Shortfall {
            asked: *asked,
            free: 0,
            why: ShortOf::Room,
        }),
        _ => None,
    }
}

/// **What a pool refusal crosses as** on this device ([`DeviceErrors::pool_refusal`]).
pub(crate) fn pool_refusal_of(refusal: PoolRefusal) -> AppleRefusal {
    match refusal {
        // **the room road's own sentence, whole** (AMD's `PoolRoomShort { detail }`): `pool_room_short: ... landing=<L>
        // bytes_short=<B>`, whose figures the host reads (a landing above zero is room on its way, a wait on the
        // device's own moves, never a pool run dry); `BUSY`, `MEMORY`
        PoolRefusal::RoomShort { detail, .. } => AppleRefusal::RoomShort(detail),
        PoolRefusal::ImportShort { bytes_short, .. } | PoolRefusal::Landing { bytes_short, .. } => {
            AppleRefusal::BudgetShort {
                asked: bytes_short,
                free: 0,
            }
        }
        PoolRefusal::NeverHolds { detail } => AppleRefusal::InputRefused(detail),
        // the manager's own fault, by name: not the request's, and no lost device
        PoolRefusal::Fault { detail } => AppleRefusal::NotComputed(detail),
        PoolRefusal::Table(refusal) => {
            AppleRefusal::NotComputed(format!("the seat pool refused: {refusal}"))
        }
    }
}

pub(crate) fn ordinary_busy(error: &AppleRefusal) -> bool {
    error.refusal_class() == tenta_device::plugin::refusal::RefusalClass::Busy
}

/// **The lost class** (`DEVICE_LOST`, a command buffer the device did not complete) for a cut
/// that failed after the table moved; one that already is kept as it is.
pub(crate) fn torn_of(error: AppleRefusal) -> AppleRefusal {
    match error {
        lost @ AppleRefusal::Device(MetalError::Execution(_)) => lost,
        other => AppleRefusal::Device(MetalError::Execution(format!(
            "a pool cut failed after its blocks moved: {other:?}"
        ))),
    }
}

impl<H: ArenaHost> DeviceErrors for AppleArenas<'_, H> {
    type Error = AppleRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> AppleRefusal {
        pool_refusal_of(refusal)
    }

    fn is_ordinary_busy(error: &AppleRefusal) -> bool {
        ordinary_busy(error)
    }

    /// **The lost class** for a cut that failed after the table moved ([`torn_of`]).
    fn torn(error: AppleRefusal) -> AppleRefusal {
        torn_of(error)
    }
}

impl<H: ArenaHost> PoolArena for AppleArenas<'_, H> {
    fn caps(&self) -> DeviceCaps {
        // a pool with a disk store spills as jobs on the card's one copy queue (`crate::pool_copies`); one without spills
        // nothing
        let store = self.host.pool().jobs().has_store();
        DeviceCaps {
            extents: true,
            // a map or an unmap re-cuts every arena's buffer
            arenas_move: true,
            host_extents: false,
            copy_queue: store,
            unified: true,
            unmap_credit: UnmapCredit::AtUnmap,
            spill_road: store.then_some(tenta_pool_runtime::SpillRoad::CopyQueueJobs),
            // Metal hands out a new buffer cleared
            zeroed_at_map: true,
            queue_loss_is_device_loss: true,
            registers_off_thread: false,
        }
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        let pool = self.host.pool();
        let paging = pool.paging();
        let extents = u32::try_from(pool.pool_blocks().div_ceil(EXTENT_BLOCKS)).unwrap_or(u32::MAX);
        self.host
            .arenas()
            .into_iter()
            .enumerate()
            .map(|(place, (kind, _))| {
                let block_bytes = match kind {
                    ArenaKind::Key { .. } => paging.key_block_bytes() as u64,
                    ArenaKind::Value { .. } => paging.value_block_bytes() as u64,
                    ArenaKind::Records | ArenaKind::RingBank => 0,
                };
                ArenaGeometry {
                    kind,
                    // the arena's own span: an offset into its buffer of the moment above it (the module's note)
                    base: DeviceAddr(crate::pool_copies::arena_base(place)),
                    block_bytes,
                    extent_bytes: block_bytes * EXTENT_BLOCKS as u64,
                    extents,
                    host_extents: 0,
                    scratch_block: None,
                }
            })
            .collect()
    }

    fn account(&self) -> Option<&Account> {
        self.host.pool().account()
    }

    fn map_extent(&mut self, index: u32) -> AppleResult<MapOutcome> {
        Ok(self.map_extents(index, 1)?.outcome)
    }

    /// One re-cut of every arena for the whole range, all or none.
    fn map_extents(&mut self, first: u32, count: u32) -> AppleResult<ExtentsMapped> {
        let end = first.saturating_add(count);
        let pool_blocks = self.host.pool().pool_blocks();
        // a range that begins past the pool names extents this device has not
        if (first as usize).saturating_mul(EXTENT_BLOCKS) >= pool_blocks {
            return Err(AppleRefusal::OutOfRange);
        }
        let target = (end as usize)
            .saturating_mul(EXTENT_BLOCKS)
            .min(pool_blocks);
        // what refused maps took from the budget comes back where the device has it again, as before the engines'
        // own growth
        let device = self.device;
        self.host.pool_mut().recover(|| device.can_give());
        if target <= self.host.pool().committed_blocks() {
            return Ok(ExtentsMapped {
                held: count,
                reached: end,
                mapped_to: end,
                outcome: MapOutcome::WasMapped,
            });
        }
        // **a growth goes ahead of the ask** (the module's note, answered by `mapped_to`): a quarter past what is cut,
        // within what the budget backs, since a re-cut makes the whole of every buffer resident anew
        let records = self.host.records_still_wanted(None, true);
        let cut = self.host.pool().growth_margin(target, records);
        let mapped_to = if cut >= pool_blocks {
            u32::try_from(pool_blocks.div_ceil(EXTENT_BLOCKS)).unwrap_or(u32::MAX)
        } else {
            u32::try_from(cut / EXTENT_BLOCKS).unwrap_or(u32::MAX)
        }
        .max(end);
        match self.host.recut(self.device, cut) {
            Ok(()) => Ok(ExtentsMapped {
                held: count,
                reached: end,
                mapped_to,
                outcome: MapOutcome::Mapped,
            }),
            Err(refusal) => match short_of(&refusal) {
                Some(shortfall) => Ok(ExtentsMapped {
                    held: 0,
                    reached: first,
                    mapped_to: first,
                    outcome: MapOutcome::NeedsRoom {
                        arena: ArenaId(0),
                        short: Short::Ledger(shortfall),
                    },
                }),
                None => Err(refusal),
            },
        }
    }

    /// A re-cut of every arena down to the extent's first block, at least one block (a pool is never cut to
    /// nothing): every extent from `index` up goes, which is what a caller that gives extents back from the top
    /// down asks. `false` where nothing above that is cut. An extent that holds a live block is refused here: the
    /// pool's own check is only made under a budget.
    fn unmap_extent(&mut self, index: u32) -> AppleResult<bool> {
        let target = (index as usize).saturating_mul(EXTENT_BLOCKS).max(1);
        if target >= self.host.pool().committed_blocks() {
            return Ok(false);
        }
        // the table lent to a backing (a provided road's in-place cut) is refused by name, never read
        let live = self.host.pool().held_extent()?;
        if target < live {
            return Err(AppleRefusal::InputRefused(format!(
                "extent {index} holds a live block: the pool is cut at {target} blocks only above the {live} it holds"
            )));
        }
        self.host.recut(self.device, target)?;
        Ok(true)
    }

    fn map_host_extent(&mut self, _index: u32) -> AppleResult<bool> {
        Err(AppleRefusal::NotComputed(
            "this device has no host store: its memory is the host's".to_owned(),
        ))
    }

    /// Nothing is parked: a dropped buffer is credited at its drop.
    fn retired(&mut self) -> u64 {
        0
    }

    fn free_now(&mut self) -> u64 {
        self.device.can_give()
    }

    /// **This device frees memory only by a whole re-cut** (a buffer is cut whole, and every byte past the cut goes
    /// with it), so a relocation moves every held block past the cut, a prefix's shared and frozen ones too, and the
    /// executor renames the prefix handles and seat images from the answered moves. Stated on the arenas, so every road
    /// that pairs this view (`tenta_pool_runtime::Paired`) relocates by it, and the cut reads it.
    /// **A re-cut gives memory back, never an extent in place** (the module's note): the roads that pair this view with
    /// a compute view (the give-back after a spill, an import's room) cut once for the whole range through this
    /// device's own [`PoolCut::cut_to`] ([`ArenaHost::recut_moving`]), not one full re-cut an extent.
    fn cuts_whole(&self) -> bool {
        true
    }

    fn cut_whole(&mut self, cut: Cut<'_>) -> Option<Result<CutDone, CutError<AppleRefusal>>> {
        Some(PoolCut::cut_to(self, cut))
    }

    fn relocates_by(&self) -> tenta_pool_runtime::RelocationRule {
        tenta_pool_runtime::RelocationRule::RenumberBelow
    }
}

impl<H: ArenaHost> Resolve for AppleArenas<'_, H> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        let Some(block_bytes) = self.block_bytes(arena).filter(|bytes| *bytes != 0) else {
            return Vec::new();
        };
        let within =
            (first as usize).saturating_add(count as usize) <= self.host.pool().committed_blocks();
        if count == 0 || !within {
            return Vec::new();
        }
        vec![(
            DeviceAddr(
                crate::pool_copies::arena_base(arena.0 as usize) + u64::from(first) * block_bytes,
            ),
            u64::from(count) * block_bytes,
        )]
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        let Loc::Block {
            arena,
            block,
            offset,
        } = place
        else {
            return None;
        };
        let block_bytes = self.block_bytes(arena)?;
        let within = (block as usize) < self.host.pool().committed_blocks() && offset < block_bytes;
        within.then(|| {
            DeviceAddr(
                crate::pool_copies::arena_base(arena.0 as usize)
                    + u64::from(block) * block_bytes
                    + offset,
            )
        })
    }
}

impl<H: ArenaHost> ComputeOrder for AppleArenas<'_, H> {
    /// Nothing is in flight under an engine (the module's note).
    fn quiesce(&mut self) -> AppleResult<()> {
        Ok(())
    }

    fn in_flight(&self) -> InFlight {
        InFlight {
            chained: 0,
            ahead: false,
            pending_verify: self.host.pending_verify(),
        }
    }

    /// **The card's jobs touching the arenas run to their end** ([`order_behind_jobs`]): the pool's one job table holds
    /// group 44's moves and, on a pool with a disk store, its spill and fill jobs on the host copy thread, whose copies
    /// resolved addresses in the buffers of the moment. Nothing where no job is pending (a pool without a store whose
    /// table is idle). The copies this view makes itself complete in the call (`copy_now` is a memory copy).
    fn settle_copy_jobs(&mut self) -> AppleResult<()> {
        order_behind_jobs(self.host)
    }

    /// A memory copy on shared storage, between command buffers.
    fn copy_now(&mut self, copies: &[CopyOp]) -> AppleResult<()> {
        for copy in copies {
            let (from, source) = self.span(copy.src, copy.bytes)?;
            let (to, destination) = self.span(copy.dst, copy.bytes)?;
            let mut arenas = self.host.arenas_mut();
            if from == to {
                let buffer = arenas.get_mut(from).ok_or(AppleRefusal::OutOfRange)?;
                if source.end > buffer.byte_len() || destination.end > buffer.byte_len() {
                    return Err(AppleRefusal::OutOfRange);
                }
                buffer.as_bytes_mut().copy_within(source, destination.start);
            } else {
                let bytes = arenas
                    .get(from)
                    .and_then(|buffer| buffer.as_bytes().get(source))
                    .ok_or(AppleRefusal::OutOfRange)?
                    .to_vec();
                arenas
                    .get_mut(to)
                    .and_then(|buffer| buffer.as_bytes_mut().get_mut(destination))
                    .ok_or(AppleRefusal::OutOfRange)?
                    .copy_from_slice(&bytes);
            }
        }
        Ok(())
    }

    fn send_row(&mut self, table: RowTable, at: usize, bytes: &[u8]) -> AppleResult<()> {
        match table {
            RowTable::Pool => self.host.pool_mut().send_row(at, bytes),
            RowTable::GridAppend => Err(AppleRefusal::NotComputed(
                "this device has no grid append table".to_owned(),
            )),
        }
    }
}

impl<H: ArenaHost> AppleArenas<'_, H> {
    /// **Every move made inside the buffers of the moment**: each moved block of every cache arena copied from its
    /// place to its target (the moves are disjoint, so the order of the copies moves no bit).
    fn move_in_place(&mut self, moves: &[BlockMove]) -> AppleResult<()> {
        let arenas =
            u32::try_from(self.host.arenas().len()).map_err(|_| AppleRefusal::OutOfRange)?;
        let mut copies = Vec::with_capacity(moves.len() * arenas as usize);
        for index in 0..arenas {
            let arena = ArenaId(index);
            let Some(bytes) = self.block_bytes(arena).filter(|bytes| *bytes != 0) else {
                continue;
            };
            for one in moves {
                copies.push(CopyOp {
                    dst: Loc::Block {
                        arena,
                        block: one.to,
                        offset: 0,
                    },
                    src: Loc::Block {
                        arena,
                        block: one.from,
                        offset: 0,
                    },
                    bytes,
                });
            }
        }
        self.copy_now(&copies)
    }
}

/// **The cut as one re-cut** (ADR-0069 A2, the Apple's ask 2): where extents are given back, the arenas are cut once
/// for `keep` extents and each moved block's bytes copied once, from the old buffers into the new ones
/// ([`ArenaHost::recut_moving`]); where nothing is given back (or the smaller buffers cannot be made beside the old
/// ones, an ordinary `BUSY` of room), the moves are made inside the buffers of the moment and nothing is given. So a
/// refusal of room never tears the pool: the moves are made either way. Any other failure of a cut with moves is
/// [`CutError::Torn`], of one without [`CutError::Device`]. The re-cut makes the new buffers beside the old ones and
/// holds them to what the device can give by its own check (the engines' `past_device`). `backed` is answered from
/// what is cut after the call. No compute wait comes first (the default's `recut_wait`): no pass is in flight under an
/// engine (the module's note); the card's copy jobs are ordered before the moves and the re-cut ([`order_behind_jobs`],
/// [`replace_ordered`]).
impl<H: ArenaHost> PoolCut for AppleArenas<'_, H> {
    fn cut_to(&mut self, cut: Cut<'_>) -> Result<CutDone, CutError<AppleRefusal>> {
        let moved = !cut.moves.is_empty();
        let fail = |error: AppleRefusal| {
            if moved {
                CutError::Torn(error)
            } else {
                CutError::Device(error)
            }
        };
        // no copy of the card's queue runs across the moves made in place (the re-cut orders itself the same way)
        order_behind_jobs(self.host).map_err(fail)?;
        let committed = self.host.pool().committed_blocks();
        // the extents this view holds, answered from what is cut
        let held = |host: &H| {
            u32::try_from(host.pool().committed_blocks().div_ceil(EXTENT_BLOCKS))
                .unwrap_or(u32::MAX)
        };
        let keep_blocks = (cut.keep as usize)
            .saturating_mul(EXTENT_BLOCKS)
            .min(self.host.pool().pool_blocks())
            .max(1);
        if cut.keep < cut.backed && keep_blocks < committed {
            // the manager relocated the table first, so no live block lies past the cut; one that does is refused by
            // name, as `unmap_extent` refuses it (a pool cut at its size has no budget to check it in its commit). A cut
            // the manager makes with the table lent is held to the held blocks by the manager itself (its
            // `plan_give_back` limits the table to the cut first)
            // the table lent (the manager's own cut) answers no extent here: the manager holds the cut itself
            let live = self.host.pool().held_extent().unwrap_or(0);
            if keep_blocks < live {
                return Err(fail(AppleRefusal::InputRefused(format!(
                    "a cut to {keep_blocks} blocks below the {live} the pool holds"
                ))));
            }
            let moves: Vec<(u32, u32)> = cut.moves.iter().map(|one| (one.from, one.to)).collect();
            match self.host.recut_moving(self.device, keep_blocks, &moves) {
                Ok(()) => {
                    let backed = held(self.host);
                    return Ok(CutDone {
                        backed,
                        given: held_before(committed).saturating_sub(backed),
                    });
                }
                // the smaller buffers could not be made beside the old ones: the moves in place, nothing given
                Err(refusal) if <Self as DeviceErrors>::is_ordinary_busy(&refusal) => {}
                Err(refusal) => return Err(fail(refusal)),
            }
        }
        self.move_in_place(cut.moves).map_err(fail)?;
        Ok(CutDone {
            backed: held(self.host),
            given: 0,
        })
    }
}

/// The extents `committed` blocks fill.
fn held_before(committed: usize) -> u32 {
    u32::try_from(committed.div_ceil(EXTENT_BLOCKS)).unwrap_or(u32::MAX)
}

/// **An engine as the shared pool's host** (`tenta_pool_runtime::PoolHost`, ADR-0069 A2-3): the shared pool lent out
/// of the engine's seat pool ([`SeatPool::lend_shared`]) beside the engine itself, whose arenas the view re-cuts. The
/// re-cut reads none of the table: what it needs (the range, the blocks cut) is the seat pool's own.
pub(crate) struct AppleBacking<'a, H: ArenaHost> {
    pub(crate) shared: tenta_pool_runtime::SeatPool,
    pub(crate) host: &'a mut H,
    pub(crate) device: &'a MetalDevice,
}

impl<H: ArenaHost> DeviceErrors for AppleBacking<'_, H> {
    type Error = AppleRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> AppleRefusal {
        AppleArenas::<H>::pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &AppleRefusal) -> bool {
        AppleArenas::<H>::is_ordinary_busy(error)
    }

    fn torn(error: AppleRefusal) -> AppleRefusal {
        AppleArenas::<H>::torn(error)
    }
}

impl<H: ArenaHost> tenta_pool_runtime::RecordDemand for AppleBacking<'_, H> {
    fn record_granule(&self) -> Option<u64> {
        self.host.pool().account().map(Account::granule)
    }

    /// The engine's own records until the shared record table lands (ADR-0069 step 4a): what it holds spare.
    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        self.host.spare_record_bytes()
    }

    fn records_still_wanted(&self, region: Option<usize>, optional: bool) -> u64 {
        self.host.records_still_wanted(region, optional)
    }

    fn seat_record_charges(&self) -> tenta_pool_runtime::RecordCharges {
        tenta_pool_runtime::RecordCharges::default()
    }

    fn give_back_spare_records(&mut self) -> AppleResult<()> {
        self.host.give_back_spare_records()
    }
}

impl<H: ArenaHost> tenta_pool_runtime::PoolHost for AppleBacking<'_, H> {
    type Arena<'b>
        = AppleArenas<'b, H>
    where
        Self: 'b;

    fn pool_mut(&mut self) -> &mut tenta_pool_runtime::SeatPool {
        &mut self.shared
    }

    fn pool_and_arena(&mut self) -> (&mut tenta_pool_runtime::SeatPool, AppleArenas<'_, H>) {
        (&mut self.shared, AppleArenas::new(self.host, self.device))
    }

    /// **Nothing more to wait for here**: every pass of an engine is complete when its word returns (the module's note on
    /// quiesce), and every re-cut, map, unmap and in-place move of the arenas orders itself behind the card's jobs
    /// touching them (the spill and fill jobs of a pool with a disk store, group 44's moves) and swaps the copy queue's
    /// places after ([`replace_ordered`], [`order_behind_jobs`]), so a wait before it would wait for nothing it does not.
    fn recut_wait(&mut self) -> AppleResult<()> {
        Ok(())
    }
}

/// **Backs the engine's pool until its table may hand out `blocks` blocks** (ADR-0069 A2-3): the shared backing,
/// `tenta_pool_runtime::back_kv`, over the device view, the shared pool lent for the call and taken back on every road.
/// A backing that ended short answers the refusal it ended on ([`SeatPool::refusal_of_short`]); one at the pool's
/// bound answers `Ok`, the table's own refusal naming what it cannot hold.
pub(crate) fn back_pool<H: ArenaHost>(
    host: &mut H,
    device: &MetalDevice,
    blocks: usize,
) -> AppleResult<()> {
    if host.pool().extents().is_none() {
        return Ok(());
    }
    let shared = host.pool_mut().lend_shared()?;
    let mut backing = AppleBacking {
        shared,
        host,
        device,
    };
    let backed = tenta_pool_runtime::back_kv(&mut backing, blocks);
    let AppleBacking { shared, host, .. } = backing;
    host.pool_mut().return_shared(shared);
    answer_backing(host, backed)
}

/// **A backing's answer as a word's**: short is the refusal it ended on (`BUSY`), the pool's bound `Ok` (the table's
/// own refusal names what it cannot hold).
fn answer_backing<H: ArenaHost>(
    host: &H,
    backed: AppleResult<tenta_pool_runtime::Backing>,
) -> AppleResult<()> {
    match backed? {
        tenta_pool_runtime::Backing::Short(short) => Err(host.pool().refusal_of_short(&short)),
        tenta_pool_runtime::Backing::Backed | tenta_pool_runtime::Backing::AtExtentBound => Ok(()),
    }
}

/// **Backs up to `more` blocks past the backed ones, beside the records the promised seats still want** (ADR-0069
/// A2-5: `tenta_pool_runtime::back_kv_past_records`, `optional` counting the drafting records too).
fn back_past_records<H: ArenaHost>(
    host: &mut H,
    device: &MetalDevice,
    more: usize,
    optional: bool,
) -> AppleResult<()> {
    if host.pool().extents().is_none() {
        return Ok(());
    }
    let shared = host.pool_mut().lend_shared()?;
    let mut backing = AppleBacking {
        shared,
        host,
        device,
    };
    let backed = tenta_pool_runtime::back_kv_past_records(&mut backing, more, optional);
    let AppleBacking { shared, host, .. } = backing;
    host.pool_mut().return_shared(shared);
    answer_backing(host, backed)
}

/// **No copy queue, no job table** (the module's note): a relocation orders behind nothing.
struct NoCopyJobs;

impl DeviceErrors for NoCopyJobs {
    type Error = AppleRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> AppleRefusal {
        pool_refusal_of(refusal)
    }

    fn is_ordinary_busy(error: &AppleRefusal) -> bool {
        ordinary_busy(error)
    }

    fn torn(error: AppleRefusal) -> AppleRefusal {
        torn_of(error)
    }
}

impl tenta_pool_runtime::BlockMoveOrder for NoCopyJobs {
    fn jobs_idle(&self) -> bool {
        true
    }

    fn order_before_block_moves(
        &mut self,
        _touched: &[(DeviceAddr, DeviceAddr)],
    ) -> AppleResult<()> {
        Ok(())
    }
}

/// **Cuts the engine's caches down to `target` blocks through the shared manager's relocation and cut** (ADR-0069
/// A2-4: `tenta_pool_runtime::SeatPool::relocate_and_cut_moving` over the device view, this device's
/// `RelocationRule::RenumberBelow`, `Give::RoomPast(target)`, the shared pool lent for the call): every block held past
/// the target, a cached prefix's included, renumbered below it in the table, the arenas re-cut once with each moved
/// block's bytes copied ([`ArenaHost::recut_moving`]), the moved rows sent after. Answers the moves `(from, to)`, which
/// the caller renames every prefix handle and seat image being received by. **A cut that fails after the table moved
/// tears the pool** ([`SeatPool::tear`], [`AppleRefusal::PoolTorn`]: the rows the kernels read may name blocks the
/// buffers do not hold); a refusal before it changes nothing.
pub(crate) fn trim_to<H: ArenaHost>(
    host: &mut H,
    device: &MetalDevice,
    target: usize,
) -> AppleResult<Vec<(u32, u32)>> {
    if host.pool().extents().is_none() {
        return Ok(Vec::new());
    }
    let mut shared = host.pool_mut().lend_shared()?;
    let floor = target.div_ceil(EXTENT_BLOCKS);
    let cut = {
        let mut view = AppleArenas::new(&mut *host, device);
        shared.relocate_and_cut_moving(
            &mut view,
            &mut NoCopyJobs,
            Some(target),
            tenta_pool_runtime::Give::RoomPast(floor),
            &std::collections::BTreeSet::new(),
            (0, true),
        )
    };
    host.pool_mut().return_shared(shared);
    match cut {
        Ok(cut) => Ok(cut.moves.iter().map(|one| (one.from, one.to)).collect()),
        // the fencing class: a failure once the table moved
        Err(AppleRefusal::Device(MetalError::Execution(detail))) => {
            host.pool_mut().tear();
            eprintln!("tenta-backend-apple-gpu pool_torn {detail}");
            Err(AppleRefusal::PoolTorn)
        }
        Err(refusal) => Err(refusal),
    }
}

/// **Backs what a pass that writes `writes` (`(seat, first, reach)`: each seat's step writes from position `first`
/// through `reach`) needs past the blocks backed now**, before any of its blocks is mapped ([`SeatPool::backing_for`]):
/// nothing where it maps already. `first` is the step's first written position (a rewind's below what the seat holds,
/// a fresh import's 0), which the room road keeps every member's blocks from on a pool with a disk store.
pub(crate) fn back_for<H: ArenaHost>(
    host: &mut H,
    device: &MetalDevice,
    writes: &[(usize, usize, usize)],
) -> AppleResult<()> {
    // **a pool with a key/value disk store makes its room through the shared room road** (ADR-0069 B3): its spill jobs
    // settled, then the budget backs what it can and the oldest blocks spill to the store for the rest
    if host.pool().jobs().has_store() {
        return crate::pool_spill::room_for(host, device, writes);
    }
    let reaches: Vec<(usize, usize)> = writes
        .iter()
        .map(|&(seat, _, reach)| (seat, reach))
        .collect();
    match host.pool().backing_for(&reaches) {
        Some(blocks) => back_pass(host, device, blocks),
        None => Ok(()),
    }
}

/// **Backs the pool through `blocks` for a pass**, its blocks' and its rings' alike ([`back_for`]; a raised ring promise,
/// `DenseEngine::admit_pass`). Nothing on a pool cut at its size.
pub(crate) fn back_pass<H: ArenaHost>(
    host: &mut H,
    device: &MetalDevice,
    blocks: usize,
) -> AppleResult<()> {
    if host.pool().extents().is_none() {
        return Ok(());
    }
    // **the blocks a pass writes leave the promised seats' records their room** (AMD's `card_room_for`, A2-5): backed
    // first past every record they still want, the drafting ones included; what that leaves short, past the mandatory
    // ones alone (a seat that then finds no room for a checkpoint or a ring drafts nothing); a growth the budget still
    // cannot back is the pass's `BUSY`
    let more = |host: &H| blocks.saturating_sub(host.pool().block_limit());
    if host.pool().account().is_none() {
        return back_pool(host, device, blocks);
    }
    match back_past_records(host, device, more(host), true) {
        // short of the drafting records' room: past the mandatory ones alone, below
        Err(error) if ordinary_busy(&error) => {}
        Err(error) => return Err(error),
        Ok(()) => {}
    }
    if more(host) == 0 {
        return Ok(());
    }
    // **the spare records give way last** (as the shared backing's one give-back between two tries does): a growth
    // the budget past the mandatory records still cannot back takes the spare states', checkpoints' and replay rows'
    // bytes, once, and is asked again
    match back_past_records(host, device, more(host), false) {
        Err(error) if ordinary_busy(&error) && host.spare_record_bytes() > 0 => {
            host.give_back_spare_records()?;
            back_past_records(host, device, more(host), false)
        }
        answered => answered,
    }
}

/// **Promises a seat room, backing what the promise lacks** (AMD's `reserve_sequence`, the one road):
/// where the table cannot promise it from the blocks backed, the backing maps the shortfall and the table is asked
/// again; a promise still refused answers the table's room then. `promise` is the engine's own promise (a hybrid gives
/// its spare states back once first).
pub(crate) fn reserve_backed<H: ArenaHost>(
    host: &mut H,
    device: &MetalDevice,
    promise: impl Fn(&mut H) -> AppleResult<Option<(usize, usize)>>,
) -> AppleResult<Option<(usize, usize)>> {
    let answer = promise(host)?;
    let Some((wanted, room)) = answer else {
        return Ok(None);
    };
    if host.pool().extents().is_none() {
        return Ok(answer);
    }
    let limit = host.pool().block_limit() + wanted.saturating_sub(room);
    match back_pool(host, device, limit) {
        // a backing short of room answers the promise's shortfall, as a refused promise does
        Err(error) if AppleArenas::<H>::is_ordinary_busy(&error) => {}
        Err(error) => return Err(error),
        Ok(()) => {}
    }
    // a refused promise never answers room for itself
    Ok(promise(host)?.map(|(wanted, room)| (wanted, room.min(wanted.saturating_sub(1)))))
}

#[cfg(test)]
mod tests {
    //! The view over a pool and two cache buffers of the test's own (no engine, no model): what the manager's calls
    //! do on this device.

    use super::*;
    use crate::placement::SeatPlan;

    /// The view's extents in 256 blocks (the tests' unit: 256 blocks are 8 MiB a buffer).
    const X: u32 = (256 / EXTENT_BLOCKS) as u32;

    /// A host of one cached layer: a pool, its key and value buffers, and the engines' re-cut in small.
    struct OneLayer {
        pool: SeatPool,
        caches: Vec<MetalBuffer>,
        pending: bool,
        recuts: usize,
        /// The refusal the next `recut_moving` answers, with nothing changed (`None`: it re-cuts).
        refuse: Option<AppleRefusal>,
        /// The record bytes the promised seats still want: `(mandatory, drafting)`.
        wanted: (u64, u64),
    }

    impl ArenaHost for OneLayer {
        fn pool(&self) -> &SeatPool {
            &self.pool
        }

        fn pool_mut(&mut self) -> &mut SeatPool {
            &mut self.pool
        }

        fn arenas(&self) -> Vec<(ArenaKind, &MetalBuffer)> {
            vec![
                (ArenaKind::Key { layer: 0 }, &self.caches[0]),
                (ArenaKind::Value { layer: 0 }, &self.caches[1]),
            ]
        }

        fn arenas_mut(&mut self) -> Vec<&mut MetalBuffer> {
            self.caches.iter_mut().collect()
        }

        fn replace_arenas(&mut self, device: &MetalDevice, blocks: usize) -> AppleResult<()> {
            self.pool.commit(blocks)?;
            let paging = self.pool.paging();
            for (place, bytes) in [paging.key_cache_bytes(), paging.value_cache_bytes()]
                .into_iter()
                .enumerate()
            {
                self.caches[place] =
                    crate::seats::regrown(device, self.pool.holding(), &self.caches[place], bytes)?;
            }
            self.recuts += 1;
            Ok(())
        }

        fn replace_arenas_moving(
            &mut self,
            device: &MetalDevice,
            blocks: usize,
            moves: &[(u32, u32)],
        ) -> AppleResult<()> {
            // the engines' order for a cut down: plan (held to the device's room), build, then commit
            if let Some(refusal) = self.refuse.take() {
                return Err(refusal);
            }
            let paging = self.pool.plan_down(blocks, || device.can_give())?;
            let mut regrown = Vec::new();
            for (place, (bytes, block)) in [
                (paging.key_cache_bytes(), paging.key_block_bytes()),
                (paging.value_cache_bytes(), paging.value_block_bytes()),
            ]
            .into_iter()
            .enumerate()
            {
                let mut new =
                    crate::seats::regrown(device, self.pool.holding(), &self.caches[place], bytes)?;
                crate::seats::copy_moved_blocks(&self.caches[place], &mut new, moves, block)?;
                regrown.push(new);
            }
            self.pool.commit(blocks)?;
            self.caches = regrown;
            self.recuts += 1;
            Ok(())
        }

        fn pending_verify(&self) -> bool {
            self.pending
        }

        fn records_still_wanted(&self, _region: Option<usize>, optional: bool) -> u64 {
            self.wanted.0 + if optional { self.wanted.1 } else { 0 }
        }
    }

    fn turn() -> std::sync::MutexGuard<'static, ()> {
        crate::device_tests::DEVICE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A pool of 2,048 blocks cut at 256, one layer of 1,024 half elements a row: 32 KiB a block a buffer.
    fn host(device: &MetalDevice) -> OneLayer {
        let mut pool = SeatPool::new(
            device,
            1024,
            128,
            SeatPlan {
                seats: 2,
                window: 16_384,
                pool_blocks: 2048,
                cache: crate::placement::CacheKind::Half,
                budget: None,
                account_cap: 0,
                owner: 0,
                recurrent_state_f32: false,
            },
        )
        .expect("a pool");
        pool.start_lazy(256, 2).expect("256 blocks cut");
        let paging = pool.paging();
        let caches = vec![
            device.allocate(paging.key_cache_bytes()).expect("keys"),
            device.allocate(paging.value_cache_bytes()).expect("values"),
        ];
        OneLayer {
            pool,
            caches,
            pending: false,
            recuts: 0,
            refuse: None,
            wanted: (0, 0),
        }
    }

    /// The byte block `block` of arena `place` holds in the test's pattern: its arena and its block.
    fn pattern(place: usize, block: u32) -> u8 {
        (block % 251) as u8 ^ (place as u8 * 0x5a)
    }

    /// **A host of three extents, seat 0 freed and seat 1's 256 blocks relocated below the first extent** (the manager's
    /// relocation in the table, before its cut): the moves `(from, to)` and seat 1's blocks written with the pattern.
    fn relocated(
        device: &MetalDevice,
        ledger: Option<&tenta_cache::device_ledger::DeviceLedger>,
    ) -> (OneLayer, Vec<BlockMove>) {
        let mut host = host(device);
        if let Some(ledger) = ledger {
            // 64 MiB of budget: three extents are 48 MiB over both buffers
            let page = crate::platform::page_bytes().expect("a page");
            host.pool
                .hold_under(ledger, 64 << 20, 2, page)
                .expect("the caches under the budget");
        }
        AppleArenas::new(&mut host, device)
            .map_extents(0, 3 * X)
            .expect("768 blocks");
        host.pool
            .map_through(0, 256 * 16)
            .expect("seat 0's 256 blocks");
        host.pool
            .map_through(1, 256 * 16)
            .expect("seat 1's 256 blocks");
        let block_bytes = 32 << 10;
        for (place, cache) in host.caches.iter_mut().enumerate() {
            for block in 256..512_u32 {
                let at = block as usize * block_bytes;
                cache.as_bytes_mut()[at..at + block_bytes].fill(pattern(place, block));
            }
        }
        host.pool.release(0).expect("seat 0 released");
        let moves = host.pool.renumber_for_test(256);
        assert_eq!(moves.len(), 256, "seat 1's blocks move below the cut");
        (host, moves)
    }

    /// Every moved block's target holds its source's pattern in both arenas.
    fn moved_bytes_kept(host: &OneLayer, moves: &[BlockMove]) {
        let block_bytes = 32 << 10;
        for (place, cache) in host.caches.iter().enumerate() {
            for one in moves {
                let at = one.to as usize * block_bytes;
                assert!(
                    cache.as_bytes()[at..at + block_bytes]
                        .iter()
                        .all(|&byte| byte == pattern(place, one.from)),
                    "arena {place}: block {} keeps block {}'s bytes",
                    one.to,
                    one.from
                );
            }
        }
    }

    /// **A cut with moves is one re-cut and every moved block keeps its bytes** (ADR-0069 A2, the Apple's ask 2): three
    /// extents backed, one kept, seat 1's 256 blocks moved below the cut. The arenas are cut once to 256 blocks and the
    /// answer is one extent backed and two given; every target holds its source's bytes.
    ///
    /// **Mutation.** Re-cut without the moves, or answer the extents asked rather than the ones cut: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_cut_with_moves_is_one_recut_and_each_moved_block_keeps_its_bytes() {
        let _turn = turn();
        let device = MetalDevice::open_default().expect("the device");
        let (mut host, moves) = relocated(&device, None);
        let recuts = host.recuts;
        let done = AppleArenas::new(&mut host, &device)
            .cut_to(Cut {
                backed: 3 * X,
                keep: X,
                moves: &moves,
            })
            .expect("the cut");
        assert_eq!(
            done,
            CutDone {
                backed: X,
                given: 2 * X
            }
        );
        assert_eq!(
            host.recuts,
            recuts + 1,
            "one re-cut for the moves and the give-back"
        );
        assert_eq!(host.pool.committed_blocks(), 256);
        assert_eq!(host.caches[0].byte_len(), 256 * (32 << 10));
        moved_bytes_kept(&host, &moves);
    }

    /// **A cut whose smaller buffers cannot be made still makes its moves** (an ordinary `BUSY` of room): the moves are
    /// made in the buffers of the moment and nothing is given, never a torn pool. A refusal that is not room is `Torn`
    /// for a cut with moves and the device's own for a cut without.
    ///
    /// **Mutation.** Answer a room refusal `Torn`, or give back extents the re-cut did not: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_cut_short_of_room_moves_in_place_and_any_other_refusal_tears_only_with_moves() {
        let _turn = turn();
        let device = MetalDevice::open_default().expect("the device");
        // a ledger under the device's rule (`RoomRule::BeforeMap`, as `MetalDevice`'s): its room is what the test says
        // the device can give, ample while the pool is cut and none at the cut, so the smaller buffers cannot be made
        let room = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1 << 30));
        let source = std::sync::Arc::clone(&room);
        let ledger = tenta_cache::device_ledger::DeviceLedger::with_room(
            tenta_cache::device_ledger::RoomRule::BeforeMap,
            std::sync::Arc::new(move || source.load(std::sync::atomic::Ordering::Relaxed)),
        );
        let (mut host, moves) = relocated(&device, Some(&ledger));
        let charged = |host: &OneLayer| {
            let figures = host.pool.budget_figures().expect("a budget");
            (
                host.pool.budget_caches(),
                host.pool
                    .account()
                    .map(tenta_cache::device_ledger::Account::own_mapped),
                figures.p_effective,
                figures.shrunk,
                host.pool.paging().key_cache_bytes(),
            )
        };
        let before = charged(&host);
        assert!(
            before.0.is_some_and(|bytes| bytes > 0),
            "the caches are charged"
        );
        room.store(0, std::sync::atomic::Ordering::Relaxed);
        let done = AppleArenas::new(&mut host, &device)
            .cut_to(Cut {
                backed: 3 * X,
                keep: X,
                moves: &moves,
            })
            .expect("the moves in place");
        assert_eq!(
            done,
            CutDone {
                backed: 3 * X,
                given: 0
            }
        );
        assert_eq!(host.pool.committed_blocks(), 768, "nothing given");
        assert_eq!(
            charged(&host),
            before,
            "the ledger's charge, P_effective and the paging are the three extents still held: nothing shrunk"
        );
        moved_bytes_kept(&host, &moves);
        // a refusal that is not room: the moves were handed over, so the pool is torn
        let (mut host, moves) = relocated(&device, None);
        host.refuse = Some(AppleRefusal::OutOfRange);
        let answer = AppleArenas::new(&mut host, &device).cut_to(Cut {
            backed: 3 * X,
            keep: X,
            moves: &moves,
        });
        assert!(
            matches!(answer, Err(CutError::Torn(AppleRefusal::OutOfRange))),
            "{answer:?}"
        );
        // the same refusal with no move is the device's own
        let mut host = host_with_extents(&device, 3 * X);
        host.refuse = Some(AppleRefusal::OutOfRange);
        let answer = AppleArenas::new(&mut host, &device).cut_to(Cut {
            backed: 3 * X,
            keep: X,
            moves: &[],
        });
        assert!(
            matches!(answer, Err(CutError::Device(AppleRefusal::OutOfRange))),
            "{answer:?}"
        );
        // nothing to give and nothing to move: nothing asked of the arenas
        let mut host = host_with_extents(&device, 3 * X);
        let recuts = host.recuts;
        let done = AppleArenas::new(&mut host, &device)
            .cut_to(Cut {
                backed: 3 * X,
                keep: 3 * X,
                moves: &[],
            })
            .expect("nothing to do");
        assert_eq!(
            (done, host.recuts),
            (
                CutDone {
                    backed: 3 * X,
                    given: 0
                },
                recuts
            )
        );
    }

    /// **A trim through the shared manager renumbers every held block below its target and cuts once** (ADR-0069 A2-4,
    /// under a device ledger of `RoomRule::BeforeMap`, as `MetalDevice`'s): seat 0's 256 blocks released and seat 1's
    /// 256 published as a prefix (shared and frozen), a trim to 256 blocks moves all of seat 1's blocks below it
    /// (`RelocationRule::RenumberBelow`: the prefix's too), re-cuts the arenas once for 256 blocks with every moved
    /// block's bytes kept, answers the moves, sends seat 1's row (its blocks read through the new numbers) and credits
    /// the ledger; the table hands out no block past the cut. With seat 1's row refused once the cut is made, the trim
    /// tears the pool (`PoolTorn`) and every later seat word is refused.
    ///
    /// **Mutation.** Relocate by the default rule (the prefix keeps its blocks and nothing is cut), drop the answered
    /// moves, or leave a failure after the cut untorn: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_trim_renumbers_every_held_block_below_its_target_and_cuts_once() {
        let _turn = turn();
        let device = MetalDevice::open_default().expect("the device");
        let page = crate::platform::page_bytes().expect("a page");
        let run = |refuse_row: bool| {
            let ledger = tenta_cache::device_ledger::DeviceLedger::with_room(
                tenta_cache::device_ledger::RoomRule::BeforeMap,
                std::sync::Arc::new(|| 1 << 30),
            );
            let mut host = host(&device);
            host.pool
                .hold_under(&ledger, 64 << 20, 2, page)
                .expect("the caches under the budget");
            let mut view = AppleArenas::new(&mut host, &device);
            // the rule is the arenas' own, so a pair over this view and the cut both relocate by it
            assert_eq!(
                (view.relocates_by(), view.relocation_rule()),
                (
                    tenta_pool_runtime::RelocationRule::RenumberBelow,
                    tenta_pool_runtime::RelocationRule::RenumberBelow
                )
            );
            view.map_extents(0, 3 * X).expect("768 blocks");
            host.pool.map_through(0, 256 * 16).expect("seat 0's blocks");
            host.pool.map_through(1, 256 * 16).expect("seat 1's blocks");
            host.pool
                .share(1, 256 * 16)
                .expect("seat 1's blocks published");
            let block_bytes = 32 << 10;
            for (place, cache) in host.caches.iter_mut().enumerate() {
                for block in 256..512_u32 {
                    let at = block as usize * block_bytes;
                    cache.as_bytes_mut()[at..at + block_bytes].fill(pattern(place, block));
                }
            }
            host.pool.release(0).expect("seat 0 released");
            let mapped = host.pool.budget_mapped().expect("a budget");
            if refuse_row {
                host.pool.refuse_sends_from(0);
            }
            let recuts = host.recuts;
            let answer = trim_to(&mut host, &device, 256);
            (host, answer, mapped, recuts)
        };
        let (host, answer, mapped, recuts) = run(false);
        let moves = answer.expect("the trim");
        assert_eq!(
            moves.len(),
            256,
            "every block of the prefix moves below the cut"
        );
        assert!(moves.iter().all(|&(from, to)| from >= 256 && to < 256));
        assert_eq!(host.recuts, recuts + 1, "one re-cut");
        assert_eq!(
            (host.pool.committed_blocks(), host.pool.block_limit()),
            (256, 256)
        );
        let moved: Vec<BlockMove> = moves
            .iter()
            .map(|&(from, to)| BlockMove { from, to })
            .collect();
        moved_bytes_kept(&host, &moved);
        assert_eq!(
            host.pool.mapped_blocks(1, 256).expect("seat 1's blocks"),
            moves.iter().map(|&(_, to)| to).collect::<Vec<_>>(),
            "seat 1 reads its blocks through their new numbers"
        );
        assert!(
            host.pool.budget_mapped().expect("a budget") < mapped,
            "the ledger credited"
        );
        assert!(host.pool.row(1).is_ok());
        let (mut host, answer, _, _) = run(true);
        assert!(matches!(answer, Err(AppleRefusal::PoolTorn)), "{answer:?}");
        assert!(host.pool.torn());
        assert!(matches!(host.pool.row(0), Err(AppleRefusal::PoolTorn)));
        assert!(matches!(
            host.pool.map_through(1, 300 * 16),
            Err(AppleRefusal::PoolTorn)
        ));
    }

    /// **A pass's growth leaves the promised seats' records their room** (ADR-0069 A2-5, AMD's `card_room_for`): under a
    /// budget of 32 MiB (256 blocks cut, 16 MiB; 512 blocks fill it), a pass of 480 blocks with 8 MiB of mandatory
    /// records still wanted backs to the 384 blocks the rest pays for and is refused `BUSY` (the budget's shortfall), the
    /// records' bytes left free; with 4 MiB of drafting records only, it backs past them first and, short, past the
    /// mandatory ones alone, so the pass maps; with nothing wanted it backs as before.
    ///
    /// **Mutation.** Back the pass with no regard for the records, or let a short backing fall through to a plain one:
    /// this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_passs_growth_leaves_the_promised_seats_records_their_room() {
        let _turn = turn();
        let device = MetalDevice::open_default().expect("the device");
        let page = crate::platform::page_bytes().expect("a page");
        let run = |wanted: (u64, u64)| {
            let ledger = tenta_cache::device_ledger::DeviceLedger::new();
            let mut host = host(&device);
            host.wanted = wanted;
            host.pool
                .hold_under(&ledger, 32 << 20, 2, page)
                .expect("the caches under the budget");
            let backed = back_for(&mut host, &device, &[(0, 0, 480 * 16)]);
            let free = host
                .pool
                .account()
                .map(|account| account.reach().saturating_sub(account.own_mapped()));
            (backed, host.pool.committed_blocks(), free)
        };
        // 8 MiB of states wanted: 384 blocks backed (24 MiB), the pass refused for room, 8 MiB left
        let (backed, committed, free) = run((8 << 20, 0));
        assert!(
            matches!(backed, Err(AppleRefusal::BudgetShort { .. })),
            "{backed:?}"
        );
        assert_eq!((committed, free), (384, Some(8 << 20)));
        // 4 MiB of drafting records only: short of them, the pass is backed past the mandatory ones (none)
        let (backed, committed, _) = run((0, 4 << 20));
        assert!(backed.is_ok(), "{backed:?}");
        assert!(committed >= 480, "{committed}");
        // nothing wanted: as before
        let (backed, committed, _) = run((0, 0));
        assert!(backed.is_ok(), "{backed:?}");
        assert!(committed >= 480, "{committed}");
    }

    /// A host with `extents` extents backed and nothing held.
    fn host_with_extents(device: &MetalDevice, extents: u32) -> OneLayer {
        let mut host = host(device);
        AppleArenas::new(&mut host, device)
            .map_extents(0, extents)
            .expect("the extents");
        host
    }

    /// **The geometry and the caps are this device's**: two arenas a cached layer, an extent of one block, no host
    /// store, no copy queue, one memory, a credit at the unmap.
    #[test]
    #[ignore = "opens the Metal device"]
    fn the_view_states_the_devices_geometry_and_caps() {
        let _turn = turn();
        let device = MetalDevice::open_default().expect("the device");
        let mut host = host(&device);
        let view = AppleArenas::new(&mut host, &device);
        let caps = view.caps();
        assert!(caps.extents && caps.unified && caps.zeroed_at_map);
        assert!(!caps.host_extents && !caps.copy_queue && !caps.registers_off_thread);
        assert_eq!(caps.unmap_credit, UnmapCredit::AtUnmap);
        let geometry = view.geometry();
        assert_eq!(geometry.len(), 2);
        assert_eq!(
            (geometry[0].kind, geometry[1].kind),
            (ArenaKind::Key { layer: 0 }, ArenaKind::Value { layer: 0 })
        );
        for (place, arena) in geometry.iter().enumerate() {
            assert_eq!(
                arena.base,
                DeviceAddr(crate::pool_copies::arena_base(place)),
                "an arena's own span: an offset into its buffer of the moment above its base"
            );
            assert_eq!(arena.block_bytes, 32 << 10);
            assert_eq!(arena.extent_bytes, EXTENT_BLOCKS as u64 * (32 << 10));
            assert_eq!((arena.extents, arena.host_extents), (8 * X, 0));
            assert_eq!(arena.scratch_block, None);
        }
        assert!(
            view.account().is_none(),
            "a pool cut at its size has no account"
        );
    }

    /// **A range is mapped by one re-cut, all of it or none, and what lived is kept**; an extent already held maps
    /// nothing; an unmap re-cuts down and answers whether it gave anything back; a place resolves only inside what
    /// is cut, and its address expires with the buffer.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_range_is_one_recut_and_what_lives_is_kept() {
        let _turn = turn();
        let device = MetalDevice::open_default().expect("the device");
        let mut host = host(&device);
        host.caches[0].as_bytes_mut()[..4].copy_from_slice(&[1, 2, 3, 4]);
        let mut view = AppleArenas::new(&mut host, &device);
        let block = Loc::Block {
            arena: ArenaId(1),
            block: 300,
            offset: 8,
        };
        assert_eq!(view.resolve(block), None, "past what is cut");
        assert_eq!(
            view.pieces(ArenaId(0), 250, 10),
            Vec::new(),
            "a run past the cut"
        );
        // extent zero is held
        assert_eq!(
            view.map_extents(0, 1).expect("asked"),
            ExtentsMapped {
                held: 1,
                reached: 1,
                mapped_to: 1,
                outcome: MapOutcome::WasMapped
            }
        );
        // blocks 256 to 1,023 in one re-cut
        assert_eq!(
            view.map_extents(X, 3 * X).expect("mapped"),
            ExtentsMapped {
                held: 3 * X,
                reached: 4 * X,
                mapped_to: 4 * X,
                outcome: MapOutcome::Mapped
            }
        );
        assert_eq!(
            view.resolve(block),
            Some(DeviceAddr(
                crate::pool_copies::arena_base(1) + 300 * (32 << 10) + 8
            )),
            "inside what is cut now, above arena 1's base"
        );
        assert_eq!(
            view.pieces(ArenaId(0), 250, 10),
            vec![(DeviceAddr(250 * (32 << 10)), 10 * (32 << 10))],
            "one piece a run"
        );
        assert_eq!(
            view.map_extent(2 * X).expect("asked"),
            MapOutcome::WasMapped
        );
        // the top 512 blocks go back; a second ask finds nothing to give
        assert!(view.unmap_extent(2 * X).expect("unmapped"));
        assert!(!view.unmap_extent(2 * X).expect("asked again"));
        assert_eq!(
            view.resolve(block),
            Some(DeviceAddr(
                crate::pool_copies::arena_base(1) + 300 * (32 << 10) + 8
            ))
        );
        assert!(view.unmap_extent(X).expect("unmapped"));
        assert_eq!(view.resolve(block), None, "past the cut again");
        assert!(view.free_now() > 0);
        assert!(
            matches!(view.map_extents(8 * X, 1), Err(AppleRefusal::OutOfRange)),
            "a range past the pool"
        );
        assert_eq!(view.retired(), 0);
        assert!(view.map_host_extent(0).is_err(), "no host store");
        assert_eq!(host.recuts, 3, "one re-cut a call that moved the cut");
        assert_eq!(host.pool.committed_blocks(), 256);
        assert_eq!(
            &host.caches[0].as_bytes()[..4],
            &[1, 2, 3, 4],
            "what lived is kept"
        );
    }

    /// **A range the budget cannot back is refused whole, naming what it was short of**: nothing is cut, no buffer
    /// changes, and the outcome is the manager's `NeedsRoom` for arena zero with the budget's shortfall.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_range_the_budget_cannot_back_is_refused_whole() {
        const MIB: u64 = 1 << 20;
        let _turn = turn();
        let device = MetalDevice::open_default().expect("the device");
        // a ledger of the test's own and 24 MiB of budget: 256 blocks (16 MiB over both buffers) are cut, 512 are not
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let page = crate::platform::page_bytes().expect("a page");
        let mut host = host(&device);
        host.pool
            .hold_under(&ledger, 24 * MIB, 2, page)
            .expect("16 MiB of caches under 24");
        let lengths = |host: &OneLayer| [host.caches[0].byte_len(), host.caches[1].byte_len()];
        let before = lengths(&host);
        let mut view = AppleArenas::new(&mut host, &device);
        assert!(
            view.account().is_some(),
            "a pool under a budget has its account"
        );
        let refused = view.map_extents(X, X).expect("an answer, not an error");
        assert_eq!(
            (refused.held, refused.reached),
            (0, X),
            "nothing of the range is held"
        );
        assert!(
            matches!(
                &refused.outcome,
                MapOutcome::NeedsRoom {
                    arena: ArenaId(0),
                    short: Short::Ledger(Shortfall {
                        why: ShortOf::Budget,
                        ..
                    })
                }
            ),
            "{:?}",
            refused.outcome
        );
        assert_eq!(host.recuts, 0);
        assert_eq!(host.pool.committed_blocks(), 256);
        assert_eq!(lengths(&host), before, "every arena as it was");
    }

    /// **An extent that holds a live block is not given back**, with or without a budget, and a pool is never cut
    /// to nothing.
    #[test]
    #[ignore = "opens the Metal device"]
    fn an_extent_with_a_live_block_is_not_given_back() {
        let _turn = turn();
        let device = MetalDevice::open_default().expect("the device");
        let mut host = host(&device);
        let mut view = AppleArenas::new(&mut host, &device);
        view.map_extents(X, X).expect("512 blocks");
        // seat 0 holds 300 blocks: extent one is live
        view.host
            .pool_mut()
            .map_through(0, 300 * 16)
            .expect("300 blocks");
        assert!(matches!(
            view.unmap_extent(X),
            Err(AppleRefusal::InputRefused(_))
        ));
        assert_eq!(view.host.pool().committed_blocks(), 512, "nothing was cut");
        view.host.pool_mut().release(0).expect("released");
        // extent zero down to one block, once
        assert!(view.unmap_extent(0).expect("cut"));
        assert!(!view.unmap_extent(0).expect("nothing more to give"));
        assert_eq!(view.host.pool().committed_blocks(), 1);
    }

    /// **A copy is a memory copy between places of the arenas, and a row is written into the block table**; a place
    /// outside what is cut, or a table this device has not, is refused.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_copy_moves_bytes_between_places_and_a_row_reaches_the_table() {
        let _turn = turn();
        let device = MetalDevice::open_default().expect("the device");
        let mut host = host(&device);
        let block_bytes = 32 << 10;
        host.caches[0].as_bytes_mut()[5 * block_bytes..5 * block_bytes + 3]
            .copy_from_slice(&[7, 8, 9]);
        host.pending = true;
        let mut view = AppleArenas::new(&mut host, &device);
        let at = |arena: u32, block: u32| Loc::Block {
            arena: ArenaId(arena),
            block,
            offset: 0,
        };
        view.copy_now(&[
            // inside one arena, then across to the other
            CopyOp {
                dst: at(0, 9),
                src: at(0, 5),
                bytes: 3,
            },
            CopyOp {
                dst: at(1, 2),
                src: at(0, 9),
                bytes: 3,
            },
        ])
        .expect("copied");
        assert!(
            view.copy_now(&[CopyOp {
                dst: at(0, 400),
                src: at(0, 5),
                bytes: 3
            }])
            .is_err(),
            "a place past the cut"
        );
        assert!(view.send_row(RowTable::GridAppend, 0, &[0; 4]).is_err());
        view.send_row(RowTable::Pool, 0, &[0xab, 0xcd, 0, 0])
            .expect("a row");
        assert_eq!(
            view.in_flight(),
            InFlight {
                chained: 0,
                ahead: false,
                pending_verify: true
            }
        );
        view.quiesce().expect("nothing to wait");
        assert_eq!(
            &host.caches[0].as_bytes()[9 * block_bytes..9 * block_bytes + 3],
            &[7, 8, 9]
        );
        assert_eq!(
            &host.caches[1].as_bytes()[2 * block_bytes..2 * block_bytes + 3],
            &[7, 8, 9]
        );
    }

    /// **A refusal of the manager becomes this backend's**, and only a `BUSY` is the ordinary one: a room refusal
    /// answers the budget's shortfall (its figures lost, the module's note), a claim the pool can never hold is the
    /// caller's, the table's own is carried in its sentence.
    #[test]
    fn a_pool_refusal_is_worded_as_the_backends() {
        type View = AppleArenas<'static, OneLayer>;
        let sentence = "pool_room_short: seat 1's step needs 4 blocks and the card and its store give 2 now landing=2 \
                        bytes_short=0";
        let room = View::pool_refusal(PoolRefusal::RoomShort {
            detail: sentence.to_owned(),
            short: None,
            bytes_short: 0,
        });
        assert!(
            matches!(&room, AppleRefusal::RoomShort(detail) if detail == sentence),
            "the road's sentence, whole: {room:?}"
        );
        assert_eq!(room.to_string(), sentence);
        assert!(View::is_ordinary_busy(&room));
        let import = View::pool_refusal(PoolRefusal::ImportShort {
            blocks: 4,
            bytes_short: 4096,
        });
        assert!(matches!(
            import,
            AppleRefusal::BudgetShort {
                asked: 4096,
                free: 0
            }
        ));
        let never = View::pool_refusal(PoolRefusal::NeverHolds {
            detail: "more than the pool".to_owned(),
        });
        assert!(
            matches!(&never, AppleRefusal::InputRefused(detail) if detail == "more than the pool")
        );
        assert!(!View::is_ordinary_busy(&never));
        // a refused re-cut names what it was short of
        assert_eq!(
            short_of(&AppleRefusal::BudgetShort { asked: 8, free: 2 }),
            Some(Shortfall {
                asked: 8,
                free: 2,
                why: ShortOf::Budget
            })
        );
        assert_eq!(short_of(&AppleRefusal::OutOfRange), None);
    }
}
