// =============================================================================
// File: device.rs
// Description: The device traits of the shared pool manager (ADR-0069 step 2b-1): PoolArena (extents of the one budget, the device settling its own grants), Resolve (where a place is), CopyQueue (asynchronous copy lists with monotonic fences), ComputeOrder (quiesce, synchronous copies, table rows) and HostRegions (registered host memory), over one error type a device builds its pool refusals with.
// Example: match room.after(device.map_extents(index, 1)?.outcome) { ExtentStep::GiveBack => engine.give_back_spare_records()?, ExtentStep::Short => { device.unmap_extent(index)?; } ExtentStep::Done => {} }
// =============================================================================

//! **The device owns memory, the manager owns ids** (the shape §3.4). The traits take `&mut self`
//! and need not be `Sync`: every word of a model runs under its executor's one lock.
//!
//! **What moved from the shape's §3.2** (the plan §3.1):
//!
//! - the names are step 2a's: a grant is a `tenta_cache::one_budget::Grant`, taken by
//!   `Account::request` and settled by `mapped`, `cancelled`, `refused` or `unmapped`;
//! - the room rule and `room_now` are the ledger's (`DeviceLedger::with_room`), not the arena's;
//! - **the device settles its own grants**: AMD's slot draws one grant a slot inside its map, so a
//!   whole-extent reservation by the manager (the shape's risk 10) would change the grants'
//!   granularity and the shrink of `P_effective`. [`PoolArena::map_extent`] therefore takes no
//!   grant and answers [`MapOutcome`];
//! - **the give-back between two tries of an arena is the manager's** ([`MapOutcome::NeedsRoom`],
//!   [`ExtentRoom`]): the record pools that give memory back are the engine's, which a device
//!   borrowing the engine's arenas cannot reach, so the device answers which arena is short and the
//!   manager gives back and asks again;
//! - the error is the device's own ([`DeviceErrors`]): the refusal texts stay byte for byte;
//! - [`ComputeOrder::send_row`] names its table, and [`ComputeOrder::in_flight`] answers three
//!   fields;
//! - since slice 3a-0 a card's job table is the crate's ([`crate::Jobs`]): a block move is ordered
//!   by the table's [`crate::Jobs::order_before`] or [`crate::Jobs::drain`], which ask
//!   [`CopyQueue::settle_staging`] first (no device has a staging outside the table since AMD's
//!   banks became its jobs, item A5: it is the lost queue's refusal).
//!
//! **What is not here yet**, each with the slice that needs it: `reserve` and the records' maps
//! (AMD reserves at its cut and keeps its records behind [`crate::RecordDemand`] until step 4),
//! `read_now`/`write_now` and `HostRegions::prepare` (the transfer engine, step 3).

use crate::caps::DeviceCaps;
use crate::place::{ArenaGeometry, ArenaId, CopyOp, DeviceAddr, Fence, HostRegionId, Loc};
use crate::refusal::PoolRefusal;
use crate::transfer::CopyDirection;
use crate::views::{InFlight, RowTable};
use std::fmt;
use std::ops::Range;
use std::time::Duration;
use tenta_cache::device_ledger::Account;
use tenta_cache::one_budget::{ShortOf, Shortfall};

/// **The one error type every trait of a device answers**, and how a pool refusal becomes one.
///
/// It is an associated function rather than a `From` bound because a backend's error is often a
/// foreign type (AMD's `std::io::Error`), which the orphan rule forbids converting from this
/// crate's type in the backend.
pub trait DeviceErrors {
    /// The device's error (AMD: `std::io::Error`, whose payloads its plugin classifies).
    type Error: fmt::Debug;

    /// **The device's error for a refusal of the manager**, its text [`PoolRefusal`]'s own and its
    /// class the backend's (AMD: its pool-room, never-holds and import-room payloads, which its
    /// plugin classifies).
    fn pool_refusal(refusal: PoolRefusal) -> Self::Error
    where
        Self: Sized;

    /// **Whether `error` is the ordinary `BUSY`**: done with no effect, the same word to be asked
    /// again (the step-1 refusal layer's `RefusalClass::Busy`). The manager classifies a primitive's
    /// refusal by it (a dry pool waits, anything else ends the word).
    fn is_ordinary_busy(error: &Self::Error) -> bool
    where
        Self: Sized;

    /// **The device's error for a failure after a cut moved blocks in the table** (ADR-0069 2b-4b-1,
    /// [`CutError::Torn`]): the block table names the moves' targets while the device may not hold
    /// their bytes, so no later word may run on the pool as it stands. A backend answers its own
    /// fencing class (`DEVICE_LOST`), `error` itself where it is one already (NVIDIA a driver call
    /// named `pool-cut`, the CPU and the Apple GPU their lost class). **AMD answers `error`
    /// unchanged**: its plugin classifies the card's own error as before the move, so its refusal
    /// golden lines stay byte for byte.
    fn torn(error: Self::Error) -> Self::Error
    where
        Self: Sized;
}

/// **What a refused map is short of** (the CPU's objection 1, the trait shape §7.5), so the
/// manager asks the givers that move it. Not `Copy`: the ledger's [`Shortfall`] is not; `Clone`
/// so a [`PoolRefusal::RoomShort`] can carry it (ADR-0069 2b-A, ask 7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Short {
    /// **The device refused and says no more** (`RoomRule::DriverRefuses`: AMD, NVIDIA): a
    /// give-back of spare records may move it.
    Device,
    /// **The ledger refused before the map** (`RoomRule::BeforeMap`): `why` is `P`, the room or the
    /// cap. A shortfall of the cap ([`ShortOf::Cap`]) is the pool's at once: no give-back moves it.
    Ledger(Shortfall),
}

/// **What [`PoolArena::map_extent`] did.**
#[derive(Debug, PartialEq, Eq)]
pub enum MapOutcome {
    /// Some arena's slot of the extent was mapped by this call.
    Mapped,
    /// Every arena already held the extent: nothing was mapped.
    WasMapped,
    /// **The budget or the driver could not give `arena` its slot of the extent now** (a dry pool,
    /// never a lost device), and `short` says what it is short of. The arenas before it keep the
    /// slots this call mapped, so the next call after a give-back resumes at `arena`; the manager
    /// decides between giving back and giving the extent up ([`ExtentRoom`]).
    NeedsRoom { arena: ArenaId, short: Short },
}

/// **What [`PoolArena::map_extents`] did over a range of extents.**
#[derive(Debug, PartialEq, Eq)]
pub struct ExtentsMapped {
    /// The extents from the range's first that every arena holds now, in order.
    pub held: u32,
    /// **One past the last extent of the range any arena may hold now**: what the manager gives
    /// back when the pool is short (every extent from `first + held` to here). A device that maps
    /// extent by extent answers `first + held + 1` after a refusal (the one extent it began);
    /// one that maps an arena's whole range in one call answers the range's end; **a device that
    /// asks the whole range once over every arena** (one whose arenas move,
    /// [`DeviceCaps::arenas_move`]) answers a refusal with nothing kept: `reached = first` with
    /// `held = 0`, so the manager gives nothing back.
    pub reached: u32,
    /// **One past the last extent every arena holds after the call** (ADR-0069 2b-A, the Apple's
    /// ask 3), at least `first + held`: a device that maps in place answers `first + held`; one
    /// that maps ahead of the range asked (the Apple's growth a quarter past what is committed, in
    /// whole extents) answers how far it went, at most the arenas' extents. The manager counts every
    /// extent below it backed and remembers the part past the range asked as the pool's `ahead`.
    pub mapped_to: u32,
    /// [`MapOutcome::Mapped`] when this call mapped some slot and every extent of the range is
    /// held; [`MapOutcome::WasMapped`] when every one was held already; otherwise the refusal of
    /// extent `first + held`.
    pub outcome: MapOutcome,
}

/// **The manager's rule between two tries of one extent** (AMD's `back_kv_extents`): an arena that
/// needs room is given room once, by the records' give-back, and asked again; the same arena needing
/// room again after its give-back is the pool's shortfall, and the extent is given back whole. Every
/// later arena gets its own give-back, and every extent starts a fresh rule (the manager makes a
/// new one once an extent is held).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtentRoom {
    /// The arena the last give-back was for.
    gave_for: Option<ArenaId>,
}

/// **What the manager does next with an extent** ([`ExtentRoom::after`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtentStep {
    /// The extent is mapped in every arena.
    Done,
    /// Give the spare records back, then map the extent again.
    GiveBack,
    /// The pool is short: give the extent back whole ([`PoolArena::unmap_extent`]) and refuse.
    Short,
}

impl ExtentRoom {
    /// **The step after a map answered `outcome`**: [`Short::Device`] as AMD's rule has it, and a
    /// shortfall of the account's cap ([`ShortOf::Cap`]) short at once, since no give-back moves a
    /// cap.
    pub fn after(&mut self, outcome: MapOutcome) -> ExtentStep {
        match outcome {
            MapOutcome::Mapped | MapOutcome::WasMapped => ExtentStep::Done,
            MapOutcome::NeedsRoom {
                short:
                    Short::Ledger(Shortfall {
                        why: ShortOf::Cap, ..
                    }),
                ..
            } => ExtentStep::Short,
            MapOutcome::NeedsRoom { arena, .. } if self.gave_for == Some(arena) => {
                ExtentStep::Short
            }
            MapOutcome::NeedsRoom { arena, .. } => {
                self.gave_for = Some(arena);
                ExtentStep::GiveBack
            }
        }
    }
}

/// **The pool's arenas, backed an extent at a time from the device's one budget** (the shape's
/// `DeviceArena`).
pub trait PoolArena: DeviceErrors {
    /// What the device has.
    fn caps(&self) -> DeviceCaps;

    /// **Every arena of the pool, in the device's declaration order** (AMD: keys of every cached
    /// layer, then values): the [`ArenaId`] of an arena is its index here.
    fn geometry(&self) -> Vec<ArenaGeometry>;

    /// **The account the arenas draw on** (the device's ledger), `None` for a pool backed whole at
    /// its cut.
    fn account(&self) -> Option<&Account>;

    /// **The bytes the device itself can still give now, where that can be less than the account's
    /// free bytes**: a host whose memory other processes share (the CPU: what the system has
    /// available less its reserve and the promises not yet backed, read at the call, never kept
    /// across a word). `None` (the default: AMD, NVIDIA, the Apple GPU) says the account's free
    /// bytes are the whole truth. Read where a figure too large would give back too little
    /// ([`crate::SeatPool::give_floor`]); a backing that the account admits and the device does not
    /// is refused by the map itself, by name.
    fn room_now(&self) -> Option<u64> {
        None
    }

    /// **Maps extent `index` in every arena of the pool, in arena order**, each arena's slot against
    /// a grant the device takes and settles itself (AMD: `SlotArena::map`, one grant a slot). The
    /// first arena whose slot the budget or the driver refuses now stops the call with
    /// [`MapOutcome::NeedsRoom`], the earlier arenas keeping what they mapped; a slot already held
    /// maps nothing and takes nothing, so asking again resumes there. The manager runs the
    /// give-back and the once-an-arena rule ([`ExtentRoom`]). Any other refusal is the device's
    /// error.
    ///
    /// # Errors
    /// The device's own refusal (an address it will not take, an arena not backed in extents).
    fn map_extent(&mut self, index: u32) -> Result<MapOutcome, Self::Error>;

    /// **Maps the `count` extents from `first` in every arena** (the 3090's ask, the trait shape
    /// §6.2 item 1): a device that maps a pool's whole range in one driver call (NVIDIA's
    /// `map_beside`) overrides it; the default maps extent by extent ([`Self::map_extent`]) and
    /// stops at the first that needs room, so on AMD it is today's loop call for call. **In place**
    /// a [`MapOutcome::NeedsRoom`] keeps its meaning: the arenas before the short one keep what this
    /// call mapped, and the next call after a give-back resumes there. **A device whose arenas move**
    /// ([`DeviceCaps::arenas_move`], ADR-0069 2b-A) may instead answer a refusal for the whole range
    /// over every arena: nothing kept, `held = 0`, `reached = first`, `mapped_to = first`, and a
    /// `NeedsRoom` naming the first arena, so the manager's once-an-arena give-back runs once for the
    /// whole call. A device may map past the range asked and say so in
    /// [`ExtentsMapped::mapped_to`].
    ///
    /// # Errors
    /// As [`Self::map_extent`].
    fn map_extents(&mut self, first: u32, count: u32) -> Result<ExtentsMapped, Self::Error> {
        let mut mapped = false;
        for held in 0..count {
            let index = first.saturating_add(held);
            match self.map_extent(index)? {
                MapOutcome::Mapped => mapped = true,
                MapOutcome::WasMapped => {}
                refused @ MapOutcome::NeedsRoom { .. } => {
                    return Ok(ExtentsMapped {
                        held,
                        reached: index.saturating_add(1),
                        mapped_to: index,
                        outcome: refused,
                    });
                }
            }
        }
        Ok(ExtentsMapped {
            held: count,
            reached: first.saturating_add(count),
            mapped_to: first.saturating_add(count),
            outcome: if mapped {
                MapOutcome::Mapped
            } else {
                MapOutcome::WasMapped
            },
        })
    }

    /// **Gives extent `index` back in every arena that holds it**; `false` when none did. Its bytes
    /// return as [`DeviceCaps::unmap_credit`] says. Under `UnmapCredit::AtUnmap` the caller has
    /// quiesced every queue that may read the extent first, **except for an extent the current
    /// backing call mapped and no row names yet** (the 3090's ask, the trait shape §6.2 item 2):
    /// nothing can read it, so the manager gives it back after a short map with no quiesce. **That
    /// exception is void on a device whose arenas move** ([`DeviceCaps::arenas_move`]): there the
    /// unmap re-cuts the live blocks too, so the manager settles the copy jobs and quiesces before
    /// it as before every map ([`crate::seat_pool::recut_wait`]). The manager never asks for the
    /// extent holding a byte of an arena's [`ArenaGeometry::scratch_block`] ([`scratch_extents_of`]); a
    /// device asked for one refuses by name (an error), never `false`.
    ///
    /// # Errors
    /// The device's own refusal.
    fn unmap_extent(&mut self, index: u32) -> Result<bool, Self::Error>;

    /// **Maps store extent `index`** of every arena over host pages already placed and faulted in,
    /// charging no card ledger. **The index counts store extents from the store's first id**
    /// ([`crate::StoreBase`]), each [`crate::StoreGeometry::chunk_blocks`] store ids (the 3090's
    /// ask, the trait shape §6.2 item 5): store extent zero is the first; on AMD it is the card
    /// extent after the card's last. A refusal on any arena gives back what this call mapped;
    /// `false` when every arena held it. It is asked while the store is being reserved, before the
    /// pool states its store extents, so it is held to the index alone.
    ///
    /// # Errors
    /// The device's refusal, or a pool not backed in extents.
    fn map_host_extent(&mut self, index: u32) -> Result<bool, Self::Error>;

    /// **Retires every parked piece the queues have passed and credits it** (AMD: every arena's
    /// trim, then the card's parked credits swept): the bytes the account got back.
    fn retired(&mut self) -> u64;

    /// **What the device can give now**, read live at every call and never cached (AMD
    /// `device_memory().available()`).
    fn free_now(&mut self) -> u64;

    /// **How this device's table relocates blocks before a cut** ([`crate::RelocationRule`]), stated
    /// once, on the arenas, so every road that pairs the arena view with a compute view
    /// ([`crate::Paired`]: the give-back after a spill, an import's room) relocates by the device's
    /// own rule: single-holder blocks for a device that unmaps extents in place (the default: AMD),
    /// every held block for one whose table renumbers below a cut (NVIDIA, the Apple GPU).
    /// [`PoolCut::relocation_rule`] answers it unless a device overrides that too.
    fn relocates_by(&self) -> crate::RelocationRule {
        crate::RelocationRule::LowestFreeBelow
    }

    /// **Whether these arenas state their own cut** ([`Self::cut_whole`]); `false` by default.
    fn cuts_whole(&self) -> bool {
        false
    }

    /// **This device's own cut of the whole list, where its arenas move** ([`PoolCut::cut_to`]'s
    /// override, reached through a pair): a device that frees memory only by a re-cut answers
    /// [`Self::cuts_whole`] and its one re-cut here, so the roads that pair the arena view with a
    /// compute view ([`crate::Paired`]: the give-back after a spill, an import's room) cut once
    /// for the whole range and not an extent at a time, each a re-cut of every live byte. The pair
    /// has run the re-cut's wait over its compute order ([`crate::recut_wait`]) before it asks.
    /// `None` (the default): the arenas are cut in place ([`cut_in_place`]).
    fn cut_whole(&mut self, cut: Cut<'_>) -> Option<Result<CutDone, CutError<Self::Error>>> {
        let _ = cut;
        None
    }
}

/// **Where a place is on the device.** Shared by [`CopyQueue`] and [`ComputeOrder`].
pub trait Resolve {
    /// **The contiguous device pieces `count` blocks of `arena` from `first` occupy**, in block
    /// order: AMD answers one piece a run, card or store; NVIDIA cuts a store run at a chunk edge.
    /// Empty for an arena whose blocks hold no bytes, or a run past the arena.
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)>;

    /// The device address of `place`, `None` for a place this device does not resolve.
    fn resolve(&self, place: Loc) -> Option<DeviceAddr>;
}

/// **What a [`CopyQueue::try_submit`] did.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Submitted {
    /// Submitted; it completes at this fence.
    At(Fence),
    /// **Complete when the call returned** (a host-resident piece, a unified device's memcpy, a
    /// synchronous copy): no fence to poll. A device may answer it for any batch, so the scheduler
    /// never assumes a submission is pending. AMD never answers it.
    Done,
    /// No room until the queue reads on (the ring is full, or the card holds
    /// [`CopyQueue::batches_in_flight`] batches): nothing was written.
    Full,
}

/// **Where in a word a batch is fed** ([`CopyQueue::max_batch_bytes`], [`crate::Jobs::advance_at`]):
/// the caller says, the job table passes it on and never guesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchAt {
    /// **The feed point**: right after a word's last host copy (a step's token ids up, its pick or
    /// its row down), so no host copy of the word waits behind the batch. A device may state a
    /// larger batch here (the GB10's one host copy queue across streams: 256 MiB fed here costs the
    /// next readback nothing).
    FeedPoint,
    /// **Anywhere else**: a host copy a word still waits on may queue behind the batch, so a device
    /// states its smaller figure. Every caller that names no point feeds here
    /// ([`crate::Jobs::advance_at`] with this is what `advance` was).
    Elsewhere,
}

/// **Which failure** a copy queue had: the device states its kind, the transfer engine acts on it
/// (`evidence/TF-P02-104/adr0069-step3-transfer-engine-20261120.md` §3.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    /// The copies have stopped and nothing of them writes any more (AMD: the queue retired
    /// certainly). The engine rolls back every move the failure reached.
    MoveFailed,
    /// The device may still write what the copies named (AMD: an uncertain retirement, ADR-0032;
    /// NVIDIA: any asynchronous CUDA error). The engine skips the roll-back and holds blocks, regions
    /// and chunks; the device's refusal layer fences.
    DeviceLost,
}

/// **Where a fence stands** ([`CopyQueue::poll`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FenceState {
    Pending,
    Done,
    /// The queue failed. The kind is provisional where only the queue's retirement can say it
    /// (AMD answers [`Failure::MoveFailed`] here and the kind [`CopyQueue::lose`] answers is the one
    /// acted on).
    Failed(Failure),
}

/// **An asynchronous queue of copy lists** (AMD's SDMA queue). The scheduler over it, a card's
/// job table, is [`crate::Jobs`]; the device only submits, polls and waits.
pub trait CopyQueue: Resolve + DeviceErrors {
    /// The most bytes one copy may carry (AMD `COPY_BYTES_MOST`): the manager cuts at it.
    fn copy_bytes_most(&self) -> u64;

    /// **The most bytes one copy of the disk tier's queue may carry** (a job going
    /// [`crate::JobWay::Tier`]: a sink, a rise, the tier leg of a move in two legs), where that
    /// queue's figure is not the card's (NVIDIA's GB10: 16 MiB against the card's 32). The card's,
    /// by default.
    fn tier_copy_bytes_most(&self) -> u64 {
        self.copy_bytes_most()
    }

    /// The copies one submission carries at most (AMD `COPIES_A_SUBMISSION`, 1,024): the batch cap.
    fn copies_a_submission(&self) -> usize;

    /// **Batches the card may have in flight, over every model and every client** (host tickets,
    /// engine jobs, pool submissions), `None` for the queue's own backpressure (AMD: the ring's
    /// [`Submitted::Full`]). **Why a device states it:** on some devices everything that touches the
    /// host copy queue or frees memory waits for what is queued (the GB10: a step's token copy,
    /// `cuMemFree` and a granule's unmap wait for every queued batch), so what bounds the loop's
    /// stall is what the card holds at once. The count is the card's: the device keeps one counter a
    /// card that every model's queue on it submits through, and a [`Self::try_submit`] past it answers
    /// [`Submitted::Full`] with nothing written, as a full ring does. The scheduler also submits
    /// nothing while its own table holds this many.
    fn batches_in_flight(&self) -> Option<usize>;

    /// **The most bytes one batch carries `toward` the card ([`CopyDirection::In`]) or the host
    /// ([`CopyDirection::Out`]), fed `at` a point of the word** ([`BatchAt`]), `None` for no cap (AMD,
    /// at every point and in both directions). The scheduler ends a batch at
    /// [`Self::copies_a_submission`] copies or this many bytes, whichever comes first, asking with the
    /// job's direction and the point its caller fed at (a job of copies both ways is held to the
    /// smaller of the two directions' figures). A per-device constant table, by direction (the RTX
    /// 3090 has one host copy queue a direction) and by point: **a device's figure elsewhere is never
    /// above its figure at the feed point**, and the codec cuts a copy at `min(copy_bytes_most,
    /// max_batch_bytes(toward, Elsewhere))` ([`crate::transfer::copy_cut`]), so no copy passes a
    /// batch's cap at any point.
    fn max_batch_bytes(&self, toward: CopyDirection, at: BatchAt) -> Option<u64>;

    /// **The batches every queue of the card holds in flight now**, submitted and not yet complete:
    /// every model's job table and the device's own staging, over the card (the counter
    /// [`Self::batches_in_flight`] caps, where the device keeps one). **The job table reads only
    /// whether it is zero** (its stall rule's guard, [`crate::Jobs::advance_at`]): a table answered
    /// [`Submitted::Full`] with no batch of its own waits for another table's batch, which is no stall
    /// of its own, unless no queue of the card holds one (a slot leaked), which counts as its stall so
    /// nothing waits forever. A device that cannot count them exactly answers at least 1 while any is
    /// in flight, and 0 only when none is.
    fn batches_held_on_card(&self) -> usize;

    /// **A job's first batch reads and writes its places as the compute work already queued leaves
    /// them**, asked once a move, at its enqueue. An implementation may order the copy queue behind
    /// that work without waiting (NVIDIA: an event on the compute stream the transfer stream waits;
    /// a memcpy device: nothing), or **block the calling thread until that compute work completes**
    /// (AMD: `finish_pending` + `wait_behind`, `kernels/schedule/snapshot.rs`, which its engine runs
    /// before it enqueues a move until the transfer engine's words move, slice 3a-4; its queue answers
    /// `Ok` here). It never waits for the copy queue or another model's work, and never device-wide.
    /// The engine calls it once a move, never inside a poll.
    ///
    /// # Errors
    /// The compute queue's failure.
    fn after_compute(&mut self) -> Result<(), Self::Error>;

    /// **Submits `copies` as one submission in order**, [`Submitted::Done`] when it completed in the
    /// call, or [`Submitted::Full`] with nothing written. The scheduler ([`crate::Jobs`]) keeps the
    /// ranges they touch until they complete.
    ///
    /// # Errors
    /// More copies than a submission carries, a place the device does not resolve, a copy past
    /// [`Self::copy_bytes_most`], or the queue's failure (the caller gives it up, [`Self::lose`]).
    /// **Every error here loses the queue**: the job table reads no refusal of one submission
    /// (`CardJobs::advance` gives the queue up and every job of it fails), so a device's guard
    /// against a copy it should never be handed is a backstop that fences, never a way to refuse
    /// one job. What a device cannot move is refused before it is enqueued (its resolve answers no
    /// piece, so the expansion refuses the run with nothing in flight).
    fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, Self::Error>;

    /// **Where `fence` stands, without waiting.**
    fn poll(&mut self, fence: Fence) -> FenceState;

    /// **Waits `fence`, up to `timeout`**; a timeout is the queue's failure. The pool manager's
    /// drains only: the transfer engine never waits on the copy queue on a group 44 road.
    ///
    /// # Errors
    /// The queue's failure, or no queue.
    fn wait(&mut self, fence: Fence, timeout: Duration) -> Result<(), Self::Error>;

    /// How long a queue may move nothing with copies in flight before it is lost (AMD
    /// `TRANSFER_WAIT`, 60 s).
    fn stall_is_loss(&self) -> Duration;

    /// **Gives the queue up after a failure** and answers its kind: [`Failure::MoveFailed`] for a
    /// certain retirement, [`Failure::DeviceLost`] otherwise; after `DeviceLost` the device refuses
    /// every later submission and block move (ADR-0032).
    fn lose(&mut self) -> Failure;

    /// **Waits the device's own staging before a block move**, where a device has one outside the
    /// job table; none has since AMD's banks became the table's jobs
    /// ([`crate::transfer::BankStream`], item A5), so it waits nothing anywhere. What it still
    /// answers: **after a [`Failure::DeviceLost`] it refuses, now and at every later call** (ADR-0032: the
    /// lost queue's copies may still write anything they named, so no block may move), which is
    /// how [`crate::Jobs::order_before`] and [`crate::Jobs::drain`] refuse a block move.
    ///
    /// # Errors
    /// The staging's failure (the caller gives the queue up), or a queue lost without a certain
    /// retirement.
    fn settle_staging(&mut self) -> Result<(), Self::Error>;

    /// **Whether the pool's store is reached only through this queue** (a key/value disk tier
    /// behind a host copy thread, [`crate::host_copy::HostCopyQueue::with_disk`]: the CPU, the
    /// Apple GPU): no [`ComputeOrder::copy_now`] names a store block there, so a spill the room
    /// road would copy synchronously ([`crate::SeatPool::spill_seats`]: the asking seat's own
    /// blocks, the live and the pinned seats', an import's room, the host's spill word) is one
    /// spill job of this queue, waited inside the word. `false` by default (AMD, NVIDIA: the host
    /// store is the compute order's to copy to).
    fn store_only_behind_the_queue(&self) -> bool {
        false
    }
}

/// **What the manager needs of the compute queue.**
pub trait ComputeOrder: Resolve + DeviceErrors {
    /// **Waits every plan left in flight on every queue that reads or writes pool memory, but the
    /// copy queue's jobs** (the 3090's A5): after it no compute plan, no chained pass and no
    /// streamed pass's copies read or write a block, a record or a store slot. A device that leaves
    /// such a queue out breaks every unmap under `UnmapCredit::AtUnmap`.
    ///
    /// **The carve-out** (the shape §3.2.3): the copy queue's jobs and [`CopyQueue::try_submit`]
    /// submissions are not quiesced here. The manager orders a block move behind the ones that
    /// touch it ([`CopyQueue::settle_staging`], then [`crate::Jobs::order_before`] or
    /// [`crate::Jobs::drain`]) and unmaps only above every job's card reach. A streamed pass a failed word left in flight is taken back by the engine
    /// ([`crate::EngineHooks::recover_ring`]), which the manager asks before this where it unmaps.
    ///
    /// # Errors
    /// The queue's failure.
    fn quiesce(&mut self) -> Result<(), Self::Error>;

    /// What holds blocks in flight now.
    fn in_flight(&self) -> InFlight;

    /// **The copy-job half of the one wait before a re-cut** (ADR-0069 2b-A), asked only on a
    /// device whose arenas move ([`DeviceCaps::arenas_move`]). The wait is
    /// [`crate::seat_pool::recut_wait`]: this, then [`Self::quiesce`]. The manager reaches it two
    /// ways, which must be the same wait: here, through the compute order a give-back is handed
    /// ([`crate::SeatPool::give_back_kv_past`]), and through [`crate::PoolHost::recut_wait`] for a
    /// backing, which a host implements as `recut_wait` over this compute order.
    ///
    /// On such a device it settles the card's job table ([`crate::Jobs::settle_for_recut`], mapped
    /// through the device's own job-error mapping): no job may stay pending, since its copies name
    /// addresses the re-cut replaces. **A device whose arenas never move answers `Ok(())`** (AMD,
    /// NVIDIA, the CPU): it is never asked. A device with no copy queue yet, whose every copy is a
    /// copy of the call, answers `Ok(())` too: no job can be pending.
    ///
    /// # Errors
    /// A job still pending ([`PoolRefusal::Fault`]), or the job table's or the queue's failure.
    fn settle_copy_jobs(&mut self) -> Result<(), Self::Error>;

    /// **Copies `copies` so that they are complete before any later compute work and before
    /// [`Self::quiesce`] returns**, waiting only where the device cannot promise that order (AMD
    /// submits `copy_exact` dispatches in chunks and waits each; NVIDIA queues on the compute
    /// stream).
    ///
    /// **The order a device promises** (ADR-0069 2b-4b-1): the copies of one call are independent
    /// of one another (no copy of the call reads what another writes; a device may run them in any
    /// order or at once, and cuts them into its own submissions), and **successive calls are
    /// ordered**: a call's copies read what every earlier call wrote. The manager's cut
    /// ([`cut_in_place`]) makes one call of every move's copies, its moves disjoint
    /// ([`crate::compose_moves`]).
    ///
    /// # Errors
    /// A place the device does not resolve, or the queue's failure.
    fn copy_now(&mut self, copies: &[CopyOp]) -> Result<(), Self::Error>;

    /// **Writes a seat's row of `table` where the kernels read it**, `at` bytes in (AMD: the card's
    /// block-table buffer, or a grid card's append table).
    ///
    /// # Errors
    /// A table this device does not have, or the write's refusal.
    fn send_row(&mut self, table: RowTable, at: usize, bytes: &[u8]) -> Result<(), Self::Error>;
}

/// **Registered host memory** (group 44's regions; the transfer engine uses it in step 3).
pub trait HostRegions: DeviceErrors {
    /// **A region the backend admitted for registration**: whole pages at a page boundary, built by
    /// the backend's own `unsafe` constructor, which carries the caller's promise that the memory
    /// stays mapped until it is unregistered. This crate holds no `unsafe`.
    type Grant;

    /// The most bytes one region may still register on the device (AMD: KFD's system bound less
    /// what the process holds, shared over the cards that transfer); `None` for no bound.
    fn registrable(&self) -> Option<u64>;

    /// **Registers `grant` on every card of the model, or on none.** A refusal is ordinary (retry
    /// after giving regions back), never a lost device.
    ///
    /// # Errors
    /// The registration's refusal.
    fn register(&mut self, grant: Self::Grant) -> Result<HostRegionId, Self::Error>;

    /// **The address card `card` reads byte `offset` of `region` at**, `None` for a region this
    /// device does not hold, a card it is not registered on, or an offset past it. AMD: each card's
    /// registration reserves a card address of its own, never the pages' host address. NVIDIA and
    /// the GB10: the same address on every card. Metal: `None`.
    fn device_addr(&self, card: usize, region: HostRegionId, offset: u64) -> Option<DeviceAddr>;

    /// **The host's bytes of `region[range]`**, for the transfer engine's header write (an export,
    /// before the move is the host's) and read (an import, before any copy is submitted). Backed by
    /// the backend's `unsafe`, as AMD's header writes are; this crate holds none.
    ///
    /// # Errors
    /// A region this device does not hold, or a range past it.
    fn host_slice(
        &mut self,
        region: HostRegionId,
        range: Range<u64>,
    ) -> Result<&mut [u8], Self::Error>;

    /// **Gives a registration back**, refused (retryable) until every card has retired it.
    ///
    /// # Errors
    /// A region still named or not retired, or one this device never registered.
    fn unregister(&mut self, region: HostRegionId) -> Result<(), Self::Error>;
}

// ---- the cut (ADR-0069 2b-4b-1, the Apple's ask 2) ----------------------------------------------

/// **One block's move inside a pool**: the block id its bytes leave and the one they land in,
/// never an address (a device resolves both, [`Resolve`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BlockMove {
    pub from: u32,
    pub to: u32,
}

/// **What a cut asks of the device** ([`PoolCut::cut_to`]): the pool backs `backed` extents now and
/// keeps the first `keep` of them, every move of `moves` made first. The moves are **disjoint**: no
/// block is both a source and a target, no two moves share a source or a target (the manager
/// composes a chain of moves into one and refuses any other overlap by name before it asks,
/// [`crate::relocate::compose_moves`]). `keep >= backed` gives nothing back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut<'m> {
    pub backed: u32,
    pub keep: u32,
    pub moves: &'m [BlockMove],
}

/// **What a cut did**: the extents the pool backs after it and the extents it gave back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutDone {
    pub backed: u32,
    pub given: u32,
}

/// **Why a cut failed**, by what it leaves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CutError<E> {
    /// **No block had moved**: the device's own refusal, as a give-back answered it before the cut
    /// (a wait or an unmap refused). The pool's table and the device agree.
    Device(E),
    /// **The table had moved blocks** (a cut with moves, any failure inside it): the table names
    /// the targets and the device may not hold their bytes. The manager answers it as the device's
    /// fencing class ([`DeviceErrors::torn`]).
    Torn(E),
}

impl<E> CutError<E> {
    /// **The device's error for this failure**: a [`Self::Device`] as it is, a [`Self::Torn`]
    /// through [`DeviceErrors::torn`].
    pub fn into_device<D: DeviceErrors<Error = E>>(self) -> E {
        match self {
            Self::Device(error) => error,
            Self::Torn(error) => D::torn(error),
        }
    }
}

/// **A pool's cut: the moves made, then the extents past `keep` given back** (ADR-0069 2b-4b-1, the
/// Apple's ask 2). Every give-back and every relocation of the manager is one call of it
/// ([`crate::SeatPool::give_back_kv_past`], [`crate::SeatPool::relocate_and_cut`]); the block
/// table's relocation is the manager's before it, the row sends the manager's after it.
///
/// **The default** ([`cut_in_place`]) is the in-place road AMD and NVIDIA run: a device whose arenas
/// stay where they are takes it. **A device whose arenas move** (the Apple GPU's re-cut) overrides it
/// with one re-cut that copies each kept block once. Such an override is handed the whole list and
/// `keep` in one call, resolves no address before it is called, answers `backed` from what it holds
/// after, keeps its transient peak (the old and the new buffers at once) inside the call, and leaves
/// the scratch block and the growth's margin to the manager, which never asks a `keep` below them.
pub trait PoolCut: PoolArena + ComputeOrder {
    /// **Makes `cut`'s moves and gives back every extent past its `keep`.**
    ///
    /// # Errors
    /// [`CutError::Device`] where nothing had moved, [`CutError::Torn`] where the moves had.
    fn cut_to(&mut self, cut: Cut<'_>) -> Result<CutDone, CutError<Self::Error>>
    where
        Self: Sized,
    {
        cut_in_place(self, cut)
    }

    /// **How this device's table relocates blocks before a cut** ([`crate::RelocationRule`]), a device-stated
    /// property beside its give rule: a device that unmaps extents in place moves the single-holder blocks
    /// ([`crate::RelocationRule::LowestFreeBelow`], the default: AMD); one that frees memory only by a whole re-cut
    /// moves every held block, shared and frozen ones too ([`crate::RelocationRule::RenumberBelow`]: the Apple GPU).
    /// The default is the arenas' own statement ([`PoolArena::relocates_by`]).
    fn relocation_rule(&self) -> crate::RelocationRule {
        self.relocates_by()
    }
}

/// **The extents the scratch block's bytes lie in**, from the first of any arena's to the last of any, `None` where no
/// arena states one. **Counted in bytes, never in blocks**: an arena's block `i` starts at `i * block_bytes` and its
/// extent `n` at `n * extent_bytes`, and an extent is whole granules of the device, not always whole blocks (NVIDIA's
/// `E4M3` pools: a block of 16,640 B in extents of 6 MiB, 378 blocks and 1,536 B over). There a block the table counts
/// in extent `n` starts `n * (extent_bytes mod block_bytes)` bytes early, so the scratch block at the pool's top can lie
/// in the extent below the one its index names, or across the two (the review of the 3090's extent rule, 2026-11-26:
/// the extent found by `block / (extent_bytes / block_bytes)` was neither). Where an extent holds whole blocks the
/// range is the one extent it always was.
#[must_use]
pub(crate) fn scratch_extents_of(
    arenas: &[ArenaGeometry],
) -> Option<std::ops::RangeInclusive<u32>> {
    let index = |bytes: u64, extent: u64| u32::try_from(bytes / extent).unwrap_or(u32::MAX);
    arenas
        .iter()
        .filter_map(|arena| {
            if arena.extent_bytes == 0 || arena.block_bytes == 0 {
                return None;
            }
            let start = u64::from(arena.scratch_block?).checked_mul(arena.block_bytes)?;
            let last = start.checked_add(arena.block_bytes - 1)?;
            Some((
                index(start, arena.extent_bytes),
                index(last, arena.extent_bytes),
            ))
        })
        .reduce(|(first, last), (start, end)| (first.min(start), last.max(end)))
        .map(|(first, last)| first..=last)
}

/// Whether extent `index` holds a byte of the scratch block ([`scratch_extents_of`]).
pub(crate) fn holds_scratch(scratch: Option<&std::ops::RangeInclusive<u32>>, index: u32) -> bool {
    scratch.is_some_and(|extents| extents.contains(&index))
}

/// **The in-place cut** ([`PoolCut`]'s default):
///
/// 1. where there are moves, the one wait before any copy (the copy jobs settled and the compute
///    order quiesced on a device whose arenas move, [`crate::recut_wait`]; the compute order
///    quiesced elsewhere): nothing in flight may read or write a block as it moves;
/// 2. **one [`ComputeOrder::copy_now`] for the whole cut**: every move's copies in move order, each
///    move's in every arena in declaration order (keys before values on AMD), uncut
///    ([`crate::expand_each_move`], one pass over the list: the copies a move-by-move cut made, in
///    the same order). Since 2b-4b-1 the manager composes a chain of moves into one and refuses any
///    other overlap by name before it asks ([`crate::compose_moves`], [`Cut`]'s disjoint moves), so
///    every copy of every move is independent of every other and one call carries them all; the
///    device cuts its own submissions (AMD at `HOST_TIER_COPIES_A_SUBMIT`, 256 copies);
/// 3. where there were moves or something is given back, the same wait again: every copy has landed
///    and nothing reads an extent about to go;
/// 4. every extent from `backed - 1` down to `keep` unmapped ([`PoolArena::unmap_extent`]), **but each extent holding a
///    byte of the scratch block** ([`crate::ArenaGeometry::scratch_block`], [`scratch_extents_of`]: one extent, or two
///    where the block crosses an edge): mapped at the device's cut and read by a padded row, it stays mapped wherever
///    it sits, the extents below it given back as any other (NVIDIA's sits at the pool's top; AMD and the Apple GPU
///    state none). The cut never asks an extent the scratch block lies in, so an unmap answered `false` is an
///    extent no arena held (gone already, counted with the rest as it always was); a device asked for one it keeps
///    must refuse by name, never answer `false`.
///
/// A failure after the table moved (any failure of a cut with moves) is [`CutError::Torn`]; a
/// failure of a cut with no moves is [`CutError::Device`], the class a give-back answered before.
///
/// # Errors
/// As [`PoolCut::cut_to`]: a wait, a copy or an unmap refused, or a move one side of which the device
/// does not resolve ([`crate::UnresolvedRun`], as [`PoolRefusal::Fault`]).
pub fn cut_in_place<D: PoolCut>(
    device: &mut D,
    cut: Cut<'_>,
) -> Result<CutDone, CutError<D::Error>> {
    let moved = !cut.moves.is_empty();
    let fail = |error: D::Error| {
        if moved {
            CutError::Torn(error)
        } else {
            CutError::Device(error)
        }
    };
    let arenas_move = device.caps().arenas_move;
    let wait = |device: &mut D| {
        if arenas_move {
            crate::seat_pool::recut_wait(device)
        } else {
            device.quiesce()
        }
    };
    if moved {
        // nothing in flight reads or writes a block that moves: the wait before the first copy
        wait(device).map_err(fail)?;
        let arenas: Vec<ArenaId> = (0..device.geometry().len())
            .filter_map(|arena| u32::try_from(arena).ok().map(ArenaId))
            .collect();
        let moves: Vec<(u32, u32)> = cut.moves.iter().map(|one| (one.from, one.to)).collect();
        let expansion = crate::expand::expand_each_move(&moves, &arenas, &*device, u64::MAX)
            .map_err(|run| {
                fail(D::pool_refusal(PoolRefusal::Fault {
                    detail: run.to_string(),
                }))
            })?;
        if !expansion.copies.is_empty() {
            // **one call for the cut**: the moves are disjoint (composed, any other overlap refused
            // by name, `compose_moves`), so no copy of the call reads what another writes
            device.copy_now(&expansion.copies).map_err(fail)?;
        }
    }
    let gives = cut.keep < cut.backed;
    if moved || gives {
        // every copy landed, and nothing reads an extent about to go
        wait(device).map_err(fail)?;
    }
    let scratch = scratch_extents_of(&device.geometry());
    let mut given = 0;
    for index in (cut.keep..cut.backed).rev() {
        if holds_scratch(scratch.as_ref(), index) {
            continue;
        }
        device.unmap_extent(index).map_err(fail)?;
        given += 1;
    }
    Ok(CutDone {
        backed: cut.keep.min(cut.backed),
        given,
    })
}
